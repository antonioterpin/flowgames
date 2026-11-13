"""Module to publish images from the camera."""

import threading
import time
from collections.abc import Callable
from typing import Any

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
from flowgym import Estimator
from flowgym.flow.diagnostics import (
    flow_pair_diagnostics,
    particle_support_mask,
)
from flowgym.flow.postprocess import resize_flow
from flowgym.make import make_estimator
from tinyros import TinyNetworkConfig

from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import (
    get_loggers,
)
from flowgames.vision.camera import get_camera, get_camera_config_from_dict
from flowgames.vision.episode_video import EpisodeVideo
from flowgames.vision.estimators import make_flow_estimator
from flowgames.vision.utils import ensure_shape

VALID_CMDS = [
    # reset state of flow estimator and/or seeding density estimator
    "reset_state",
]


class ImagePublisher(ComponentNode):
    """A TinyROS node that publishes images from the camera."""

    def __init__(
        self,
        *,
        name: str,
        network_config: TinyNetworkConfig,
        config: dict[str, Any],
        pub_images: bool = True,
        pub_flow: bool = True,
        pub_seeding_density: bool = True,
        autostart: bool = True,
        key: jnp.ndarray | None = None,
    ) -> None:
        """Initializes the ImagePublisher node.

        Args:
            name: The name of the node.
            network_config: The network configuration.
            config: Configuration dictionary for the camera.
            pub_images: Whether to publish images.
            pub_flow: Whether to publish flow information.
            pub_seeding_density: Whether to publish seeding density information.
            autostart: Whether to start publishing images immediately.
            key: jnp.ndarray | None = None,
                Optional JAX random key for stochastic operations.
        """
        self.set_loggers()
        self._summary_logger.info(f"Initializing for node {name}.")

        # Basic fields
        self.name = name
        self.network_config = network_config
        self.config = config
        self.info_topic = config["info_topic"]
        self.episode_number = config["first_episode_number"]
        self.pub_images = pub_images
        self.pub_flow = pub_flow
        self.pub_seeding_density = pub_seeding_density
        # Whether compute_flow serves the sim camera's known flow instead of
        # estimating (set for real in _init_flow_estimator).
        self._ground_truth_flow = False
        self.warmup_iters = int(self.config.get("warmup_iters", 5))
        self._flow_filter_epoch = object()
        self._flow_filter: Any = None
        self.key = key if key is not None else jax.random.PRNGKey(0)

        # Command topic
        self.command_topic: str = self.config["command_topic"]

        # Flag set to True when a stop message is received
        self.stopping: bool = False

        # Camera worker state
        self._camera_running = False
        self._camera_worker: threading.Thread | None = None
        self._camera_lock = threading.Lock()
        self._latest_image_pair: tuple[np.ndarray, np.ndarray] | None = None
        # Monotonic counter bumped each time the worker stores a fresh pair, so
        # the publish loop can tell a new frame from a buffered (stale) one.
        self._frame_seq = 0
        # Terminal worker failure is separate from recoverable grab failures.
        # The launcher reads both while supervising the first-frame barrier.
        self._camera_worker_error: str | None = None
        self._last_acquisition_error: str | None = None

        # A file reference for the estimator config resolves once, at load.
        if isinstance(self.config.get("ff_estimator_config"), str):
            self.config["ff_estimator_config"] = gg.load_configuration(
                self.config["ff_estimator_config"]
            )

        # Start receiving images
        camera_config = get_camera_config_from_dict(
            self.config["camera_config"]
        )
        self.camera = get_camera(camera_config=camera_config)
        self.camera.register_callbacks(self)
        self._episode_video = self._build_episode_video(
            float(camera_config.frame_rate)
        )

        # Published shapes: explicit config values win; the defaults come
        # from what the run delivers -- the selected camera's frame for the
        # image pair, the estimator's final resize for the flow field.
        if self.pub_images:
            self.image_width = int(
                self.config.get("image_width") or self.camera.width
            )
            self.image_height = int(
                self.config.get("image_height") or self.camera.height
            )
        if self.pub_flow:
            self.flow_height, self.flow_width = self._derive_flow_shape()

        # Create an example image for estimator initialization
        H, W = self.camera.height, self.camera.width
        self.example_img = np.zeros((H, W), dtype=np.uint8)

        self._init_flow_estimator(self.example_img)
        self._init_seeding_density_estimator(self.example_img)

        self._summary_logger.info(
            f"Initialization completed for node {name} with params"
            f" {self.config}."
        )

        # TinyROS init
        super().__init__(
            name=self.name,
            network_config=self.network_config,
            info_topic=self.info_topic,
        )

        self._create_camera_worker()

        if autostart:
            self.start()

    def filter_flow(
        self, flow: np.ndarray, *, episode_start_time: float | None
    ) -> np.ndarray:
        """Filter each fresh field with the configured Goggles filters.

        Reset temporal history at each episode. Shared-reference rewards receive
        this same field; timestamps and targets are not averaged.
        """
        configs = self.config.get("flow_filter_configs", [])
        if not configs:
            return flow
        if self._flow_filter_epoch != episode_start_time:
            self._flow_filter = gg.filters.create_concat_filter(
                [gg.filters.FilterConfig.from_config(c) for c in configs]
            )
            self._flow_filter_epoch = episode_start_time
        return np.asarray(self._flow_filter.step(flow))

    def _create_camera_worker(self) -> None:
        """Create the camera worker thread without starting it."""
        if self._camera_worker is not None and self._camera_worker.is_alive():
            return

        self._camera_worker = threading.Thread(
            target=self._camera_read_loop,
            daemon=True,
        )

    def start(self) -> None:
        """Start background camera acquisition."""
        if self.stopping:
            raise RuntimeError(
                "Cannot start ImagePublisher after stop was requested."
            )

        if self._camera_running:
            return

        if self._camera_worker is None:
            self._create_camera_worker()
        assert self._camera_worker is not None, "camera worker was not created"

        self._camera_running = True
        self._camera_worker.start()
        self._summary_logger.info("Started camera acquisition worker.")

    def _camera_read_loop(self) -> None:
        """Continuously read images and keep the latest pair in memory."""
        try:
            self.camera.start()
        except Exception as e:
            message = f"camera start failed: {e}"
            with self._camera_lock:
                self._camera_worker_error = message
                self._last_acquisition_error = message
            self._camera_running = False
            self._episodic_logger.error(
                f"Camera acquisition worker could not start: {e}"
            )
            return
        counter = 0
        last_pair_t = 0.0
        while self._camera_running and not self.stopping:
            counter += 1
            try:
                t_g1 = time.perf_counter()
                image1 = self.camera.grab_image()
                t_g2 = time.perf_counter()
                image2 = self.camera.grab_image()
                t_done = time.perf_counter()
                if last_pair_t > 0.0 and t_done - last_pair_t > 0.15:
                    self._episodic_logger.warning(
                        f"camera pair dt {1000 * (t_done - last_pair_t):.0f}ms"
                        f" (grab1 {1000 * (t_g2 - t_g1):.0f}ms,"
                        f" grab2 {1000 * (t_done - t_g2):.0f}ms)"
                    )
                last_pair_t = t_done
            except Exception as e:
                if self._camera_running and not self.stopping:
                    with self._camera_lock:
                        self._last_acquisition_error = str(e)
                    self._episodic_logger.warning(
                        "Camera worker failed to grab image pair number"
                        f" {counter}: {e}"
                    )
                continue

            if image1 is None or image2 is None:
                missing = (
                    f"image1 is {'not ' if image1 is not None else ''}None, "
                    f"image2 is {'not ' if image2 is not None else ''}None"
                )
                with self._camera_lock:
                    self._last_acquisition_error = missing
                self._episodic_logger.warning(
                    f"Camera worker failed to grab image pair number {counter}:"
                    f" {missing}."
                )
                continue

            with self._camera_lock:
                self._latest_image_pair = (image1, image2)
                self._frame_seq += 1
                self._last_acquisition_error = None
            # The same arrays also feed the episode's PIV video, if any.
            if self._episode_video is not None:
                self._episode_video.add_pair(image1, image2)

        self._camera_running = False

    def _apply_preprocess(
        self, img: jnp.ndarray, model: Estimator
    ) -> jnp.ndarray:
        """Apply the preprocess steps from the model to the image.

        Args:
            img: The input image. Shape (B, H, W).
            model: The model whose preprocess steps to apply.

        Returns:
            The preprocessed image.
        """
        for step in model.preprocessing_steps:
            img = step(img)
        return img

    def _init_flow_estimator(self, example_img: np.ndarray) -> None:
        """Initializes the flow estimator.

        Args:
            example_img: An example image from the camera for shape inference.
        """
        if not self.pub_flow:
            return

        self._summary_logger.info("Initializing flow estimator...")

        flow_input_width = int(
            self.config.get("flow_input_width", example_img.shape[1])
        )
        flow_input_height = int(
            self.config.get("flow_input_height", example_img.shape[0])
        )
        example_img = ensure_shape(
            example_img,
            target_height=flow_input_height,
            target_width=flow_input_width,
        )

        # Load flow estimator config
        if isinstance(self.config["ff_estimator_config"], str):
            ff_estimator_config = gg.load_configuration(
                self.config["ff_estimator_config"]
            )
        else:
            ff_estimator_config = self.config["ff_estimator_config"]

        # Zero-latency sim shortcut: serve the camera's own (known) flow
        # instead of estimating it, so rate-stress runs are not bounded by
        # estimation compute. No estimator pipeline is built.
        self._ground_truth_flow = (
            ff_estimator_config.get("estimator") == "ground_truth"
        )
        if self._ground_truth_flow:
            self._init_ground_truth_flow()
            return

        # Convert to a JAX array before crossing the FlowGym boundary.
        jax_example_img = jnp.asarray(example_img, dtype=jnp.float32)[
            jnp.newaxis, ...
        ]
        image_shape = jax_example_img.shape

        cfg = ff_estimator_config.get("config", {})
        # Create the flow field estimator
        trained_state, create_state_fn, compute_estimate_fn, model = (
            make_flow_estimator(ff_estimator_config, image_shape)
        )

        self.ff_estimator_trained_state = trained_state
        if create_state_fn is None:
            raise RuntimeError(
                "Failed to create flow field estimator functions."
            )
        self.ff_create_state_fn = create_state_fn
        self.key, subkey = jax.random.split(self.key)
        self.ff_estimator_state = create_state_fn(jax_example_img, subkey)
        # A routing estimator's per-member scores of the last flow.
        self._flow_logits: jnp.ndarray | None = None

        def _preprocess(img: Any) -> Any:
            """Apply the flow model's captured preprocessing pipeline.

            Args:
                img: Image tensor to preprocess.

            Returns:
                The model-ready image tensor.
            """
            return self._apply_preprocess(img, model=model)

        self.ff_preprocess_fn = _preprocess

        def _compute_flow_with_state(img1: Any, img2: Any, state: Any) -> Any:
            """Estimate flow with the captured model dependencies.

            Args:
                img1: First image in the estimator pair.
                img2: Second image in the estimator pair.
                state: Mutable estimator state supplied by the caller.

            Returns:
                The flow estimate and updated estimator state.
            """
            return self._compute_flow(
                img1,
                img2,
                state,
                compute_estimate_fn=compute_estimate_fn,
                estimator_trained_state=trained_state,
                preprocess_fn=self.ff_preprocess_fn,
            )

        self.ff_jit_enabled = bool(cfg.get("jit", True))
        if self.ff_jit_enabled:
            self._compute_flow_fn = jax.jit(_compute_flow_with_state)
        else:
            self._compute_flow_fn = _compute_flow_with_state

        # Warm up JIT flow path
        warmup_image = jax_example_img[0]
        for _ in range(self.warmup_iters):
            _ = self.compute_flow(warmup_image, warmup_image)

        self._summary_logger.info("Flow estimator initialized successfully.")

    def _derive_flow_shape(self) -> tuple[int, int]:
        """The published flow grid: config values, else the estimator's output.

        Returns:
            The ``(height, width)`` of the published flow field.
        """
        height = self.config.get("flow_height")
        width = self.config.get("flow_width")
        if height is not None and width is not None:
            return int(height), int(width)
        # The estimator's output: its input frame, resized or cropped by its
        # own steps.
        shape = (
            int(self.config.get("flow_input_height", self.camera.height)),
            int(self.config.get("flow_input_width", self.camera.width)),
        )
        estimator = self.config.get("ff_estimator_config") or {}
        steps = (
            estimator.get("config", {}) if isinstance(estimator, dict) else {}
        )
        for step in steps.get("preprocess", []):
            if step.get("name") in ("resize_image", "crop_special"):
                shape = (int(step["target_height"]), int(step["target_width"]))
                break
        for step in steps.get("postprocess", []):
            if step.get("name") == "resize_flow":
                shape = (int(step["target_height"]), int(step["target_width"]))
                break
        return shape

    def _init_ground_truth_flow(self) -> None:
        """Wire compute_flow to the sim camera's known flow field."""
        gt_flow_fn = getattr(self.camera, "ground_truth_flow", None)
        if gt_flow_fn is None:
            raise ValueError(
                "The 'ground_truth' flow estimator requires a camera that "
                "knows the flow its frames are generated from (the sim "
                "camera); it cannot run on hardware."
            )
        self._gt_flow_fn: Callable[[], np.ndarray] = gt_flow_fn
        # (source field, resized flow) -- rebuilt only when the field object
        # changes, so serving a static field costs a cache lookup per tick.
        self._gt_resized: tuple[np.ndarray, jnp.ndarray] | None = None
        self._summary_logger.info(
            "Flow path: zero-latency ground truth from the sim camera."
        )

    def _ground_truth_resized(self) -> jnp.ndarray:
        """The camera's ground-truth flow on the configured output grid."""
        source = self._gt_flow_fn()
        cached = self._gt_resized
        if cached is not None and cached[0] is source:
            return cached[1]
        flow = jnp.asarray(source, dtype=jnp.float32)
        if flow.shape != (self.flow_height, self.flow_width, 2):
            flow, _, _ = resize_flow(
                flow[jnp.newaxis, ...],
                target_height=self.flow_height,
                target_width=self.flow_width,
            )
            flow = flow[0]
        self._gt_resized = (source, flow)
        return flow

    def _init_seeding_density_estimator(self, example_img: np.ndarray) -> None:
        """Initializes the seeding density estimator.

        Args:
            example_img: An example image from the camera for shape inference.
        """
        if not self.pub_seeding_density:
            return

        self._summary_logger.info("Initializing seeding density estimator...")

        seeding_input_width = int(
            self.config.get("seeding_input_width", example_img.shape[1])
        )
        seeding_input_height = int(
            self.config.get("seeding_input_height", example_img.shape[0])
        )
        example_img = ensure_shape(
            example_img,
            target_height=seeding_input_height,
            target_width=seeding_input_width,
        )

        # Convert to jax array after stacking two images
        example_imgs = jax.device_put(
            jnp.stack([example_img, example_img], axis=0).astype(np.float32)
        )
        image_shape = example_imgs.shape

        # Create the seeding density estimator
        if isinstance(self.config["seeding_estimator_config"], str):
            seeding_estimator_config = gg.load_configuration(
                self.config["seeding_estimator_config"]
            )
        else:
            seeding_estimator_config = self.config["seeding_estimator_config"]
        trained_state, create_state_fn, compute_estimate_fn, _ = make_estimator(
            estimator_config=seeding_estimator_config,
            image_shape=image_shape,
            estimate_shape=(2, 1),  # two images, one density each
        )

        self.seeding_estimator_trained_state = trained_state
        if create_state_fn is None:
            raise RuntimeError(
                "Failed to create seeding density estimator functions."
            )
        self.seeding_create_state_fn = create_state_fn
        self.key, subkey = jax.random.split(self.key)
        self.seeding_estimator_state = create_state_fn(example_imgs, subkey)
        self.seeding_compute_estimate_fn = compute_estimate_fn
        seeding_cfg = seeding_estimator_config.get("config", {})

        def _compute_seeding_density_with_state(
            img1: Any, img2: Any, state: Any
        ) -> Any:
            """Estimate seeding density with captured model dependencies.

            Args:
                img1: First image in the estimator pair.
                img2: Second image in the estimator pair.
                state: Mutable estimator state supplied by the caller.

            Returns:
                The density estimate and updated estimator state.
            """
            return self._compute_seeding_density(
                img1,
                img2,
                state,
                compute_estimate_fn=compute_estimate_fn,
                estimator_trained_state=trained_state,
            )

        self.seeding_jit_enabled = bool(seeding_cfg.get("jit", True))
        if self.seeding_jit_enabled:
            self._compute_seeding_density_fn = jax.jit(
                _compute_seeding_density_with_state
            )
        else:
            self._compute_seeding_density_fn = (
                _compute_seeding_density_with_state
            )

        # Warm up JIT seeding path
        warmup_image = example_imgs[0]
        for _ in range(self.warmup_iters):
            _ = self.compute_seeding_density(warmup_image, warmup_image)

        self._summary_logger.info(
            "Seeding density estimator initialized successfully."
        )

    def get_image_snapshot(
        self,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None]:
        """Read a pair and its sequence atomically without copying frames."""
        with self._camera_lock:
            if self._latest_image_pair is None:
                return self._frame_seq, None, None
            return self._frame_seq, *self._latest_image_pair

    def get_images(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Get the latest image pair captured by the background camera worker.

        Returns:
            A tuple of two images (image1, image2). If one of the images could
            not be grabbed, None is returned in its place.
        """
        with self._camera_lock:
            if self._latest_image_pair is None:
                return None, None
            image1, image2 = self._latest_image_pair
            return image1, image2

    def latest_seq(self) -> int:
        """Sequence number of the latest grabbed pair (bumped per fresh frame).

        Lets a consumer publish once per fresh frame (sensor-paced) instead of
        re-publishing the same buffered pair on a free-running timer.
        """
        with self._camera_lock:
            return self._frame_seq

    def camera_worker_alive(self) -> bool:
        """Return whether the acquisition worker thread is alive."""
        return bool(
            self._camera_worker is not None and self._camera_worker.is_alive()
        )

    def camera_worker_error(self) -> str | None:
        """Return terminal camera-worker failure context, if any."""
        with self._camera_lock:
            return self._camera_worker_error

    def last_acquisition_error(self) -> str | None:
        """Return the latest recoverable acquisition error, if any."""
        with self._camera_lock:
            return self._last_acquisition_error

    @staticmethod
    def _compute_flow(
        image1: jnp.ndarray,
        image2: jnp.ndarray,
        estimator_state: dict[str, Any],
        *,
        compute_estimate_fn: Any,
        estimator_trained_state: Any,
        preprocess_fn: Any,
    ) -> tuple[jnp.ndarray, dict[str, Any], jnp.ndarray | None]:
        """Compute optical flow and return updated estimator state.

        The third value is a routing estimator's (ART of PIV) per-member
        scores, its ``q_values`` metric (the logits, for a classification
        router), or None for an estimator that does not route.
        """
        image1 = image1[jnp.newaxis, ...]
        image2 = image2[jnp.newaxis, ...]

        image1 = preprocess_fn(image1)

        estimator_state["images"] = (
            estimator_state["images"].at[:, -1, ...].set(image1)
        )
        next_state, metrics = compute_estimate_fn(
            image2,
            estimator_state,
            estimator_trained_state,
        )
        flow = next_state["estimates"][:, -1]
        logits = metrics.get("q_values") if isinstance(metrics, dict) else None
        if logits is not None:
            logits = jnp.reshape(logits, (-1, logits.shape[-1]))[-1]
        return flow[0], next_state, logits

    def compute_flow(
        self, image1: jnp.ndarray, image2: jnp.ndarray
    ) -> jnp.ndarray:
        """Compute the optical flow between two images.

        The images must be jax arrays of shape (H, W) and dtype float32.

        Args:
            image1: The first image.
            image2: The second image.

        Returns:
            jnp.ndarray: The computed optical flow. Shape (H, W, 2).
        """
        if not self.pub_flow:
            raise RuntimeError(
                "Flow publishing is disabled but compute_flow was called."
            )

        # Zero-latency sim path: the images are irrelevant, the camera
        # already knows the flow they were generated from.
        if self._ground_truth_flow:
            return self._ground_truth_resized()

        if not isinstance(image1, jax.Array) or not isinstance(
            image2, jax.Array
        ):
            raise ValueError("image1 and image2 must be jax arrays.")

        flow, next_state, self._flow_logits = self._compute_flow_fn(
            image1,
            image2,
            self.ff_estimator_state,
        )
        self.ff_estimator_state = next_state

        # _compute_flow already returns an unbatched (H, W, 2) field. Only the
        # resize path re-adds a batch dim, so it must strip it again; the
        # no-resize path must NOT (doing so collapsed (H, W, 2) -> (W, 2) when
        # the estimator already output the target size).
        if flow.shape != (self.flow_height, self.flow_width, 2):
            flow, _, _ = resize_flow(
                flow[jnp.newaxis, ...],
                target_height=self.flow_height,
                target_width=self.flow_width,
            )
            flow = flow[0]

        return flow

    def flow_logits(self) -> np.ndarray | None:
        """A routing estimator's (ART of PIV) member scores for the last flow.

        Returns:
            The router's score per member of the estimator's library (the
            logits, for a classification router), or None when the flow
            estimator does not route.
        """
        logits = getattr(self, "_flow_logits", None)
        if logits is None:
            return None
        return np.asarray(jax.device_get(logits), dtype=np.float64)

    def flow_choice(self) -> int | None:
        """The member a routing estimator (ART of PIV) chose for the last flow.

        Returns:
            The chosen member's index in the estimator's library, or None
            when the flow estimator does not route.
        """
        state = getattr(self, "ff_estimator_state", None)
        if not isinstance(state, dict) or "choices" not in state:
            return None
        return int(np.asarray(state["choices"]).reshape(-1)[-1])

    @staticmethod
    def _compute_seeding_density(
        image1: jnp.ndarray,
        image2: jnp.ndarray,
        estimator_state: dict[str, Any],
        *,
        compute_estimate_fn: Any,
        estimator_trained_state: Any,
    ) -> tuple[jnp.ndarray, dict[str, Any]]:
        """Compute seeding density and return updated estimator state."""
        images = jnp.stack([image1, image2], axis=0)  # shape (2, H, W)

        next_state, _ = compute_estimate_fn(
            images,
            estimator_state,
            estimator_trained_state,
        )
        seeding_density = next_state["estimates"][:, -1]  # shape (2, 1)
        return jnp.mean(seeding_density, axis=0), next_state

    def compute_seeding_density(
        self, image1: jnp.ndarray, image2: jnp.ndarray
    ) -> jnp.ndarray:
        """Compute the seeding density between two images.

        The images must be jax arrays of shape (H, W) and dtype float32.

        Args:
            image1: The first image.
            image2: The second image.

        Returns:
            jnp.ndarray: The average seeding density in the images. shape (1,).
        """
        if not self.pub_seeding_density:
            raise RuntimeError(
                "Seeding density publishing is disabled but"
                " compute_seeding_density was called."
            )

        if not isinstance(image1, jax.Array) or not isinstance(
            image2, jax.Array
        ):
            raise ValueError("image1 and image2 must be jax arrays.")

        seeding_density, next_state = self._compute_seeding_density_fn(
            image1,
            image2,
            self.seeding_estimator_state,
        )
        self.seeding_estimator_state = next_state
        return seeding_density

    def publish_images(
        self,
        *,
        topic: str,
        image_pair: np.ndarray,
        target_shape: tuple[int, int] | None = None,
    ) -> None:
        """Rescale/pack and publish an image pair.

        Expects image_pair shape (H,W,2).

        Args:
            topic: The topic to publish to.
            image_pair: The image pair to publish.
            target_shape: Optional (H, W) to resize the published pair to (for
                a smaller display image); defaults to the camera resolution.
        """
        if not self.pub_images:
            self._episodic_logger.warning(
                "Image publishing is disabled; but publish_images was called."
            )
            return

        if image_pair.ndim != 3 or image_pair.shape[-1] != 2:
            raise ValueError(
                f"image_pair must have shape (H, W, 2); got {image_pair.shape}."
            )

        # Scale the image pair to the display target (or camera resolution).
        target_h, target_w = target_shape or (
            self.image_height,
            self.image_width,
        )
        image_pair = ensure_shape(
            image_pair,
            target_height=target_h,
            target_width=target_w,
        )
        self.publish(topic=topic, message=image_pair)

    def publish_flow(self, *, topic: str, flow: np.ndarray) -> None:
        """Rescale/pack and publish flow.

        Expects flow shape (H, W, 2).

        Args:
            topic: The topic to publish to.
            flow: The flow to publish.
        """
        if not self.pub_flow:
            self._episodic_logger.warning(
                "Flow publishing is disabled; but publish_flow was called."
            )
            return

        if flow.ndim != 3 or flow.shape[-1] != 2:
            raise ValueError(
                f"flow must have shape (H, W, 2); got {flow.shape}."
            )

        # Resize to target dimensions, then scale vector components.
        # orig_height, orig_width = flow.shape[0], flow.shape[1]
        flow = ensure_shape(
            flow,
            target_height=self.flow_height,
            target_width=self.flow_width,
        )

        # if orig_width != self.flow_width:
        #     scale_x = self.flow_width / orig_width
        #     flow[..., 0] /= scale_x
        # if orig_height != self.flow_height:
        #     scale_y = self.flow_height / orig_height
        #     flow[..., 1] /= scale_y

        self.publish(topic=topic, message=flow)

    def publish_flow_diagnostics(
        self,
        image1: jnp.ndarray,
        image2: jnp.ndarray,
        flow: np.ndarray,
    ) -> None:
        """Publish optional support and correlation arrays for this flow pair.

        The images follow the exact estimator preprocessing path. Companion
        grids match the final flow grid; displacement remains in preprocessed
        image pixels. All extra preprocessing, transfers and CPU computation
        are skipped when companion topics are absent.

        Args:
            image1: First image supplied to compute_flow.
            image2: Second image supplied to compute_flow.
            flow: Final published flow, shaped (flow_height, flow_width, 2).

        Raises:
            ValueError: If the flow has a different published grid shape.
        """
        settings = self.config.get("flow_diagnostics", {})
        if not self.pub_flow or not any(
            settings.get(key) for key in ("density_topic", "correlation_topic")
        ):
            return
        if flow.shape != (self.flow_height, self.flow_width, 2):
            raise ValueError(
                "Diagnostics require the final published flow grid."
            )

        # Reuse the estimator's captured preprocessing, including its crop and
        # resize, so the arrays describe the same physical field of view.
        if self._ground_truth_flow:
            first, second = np.asarray(image1), np.asarray(image2)
        else:
            first = np.asarray(self.ff_preprocess_fn(image1[jnp.newaxis])[0])
            second = np.asarray(self.ff_preprocess_fn(image2[jnp.newaxis])[0])
        if settings.get("density_topic"):
            # The flowgym diagnostics return JAX arrays, which Portal cannot
            # serialize.
            support = np.asarray(
                particle_support_mask(
                    first,
                    second,
                    target_shape=(self.flow_height, self.flow_width),
                    **settings.get("support", {}),
                )
            )
            self.publish(topic=settings["density_topic"], message=support)
        if settings.get("correlation_topic"):
            quality = flow_pair_diagnostics(
                first, second, flow, **settings.get("correlation", {})
            )
            # The channel order is stable: zero-mean correlation, then
            # validity (0 or 1). Invalid correlation is zero, not a good score.
            payload = np.stack(
                [quality["correlation"], quality["valid"]], axis=-1
            ).astype(np.float32)
            self.publish(topic=settings["correlation_topic"], message=payload)

    def publish_seeding_density(
        self, *, topic: str, seeding_density: np.ndarray
    ) -> None:
        """Rescale/pack and publish seeding density.

        Expects seeding_density shape (1,).

        Args:
            topic: The topic to publish to.
            seeding_density: The seeding density to publish.
        """
        if not self.pub_seeding_density:
            self._episodic_logger.warning(
                "Seeding density publishing is disabled; but"
                " publish_seeding_density was called."
            )
            return

        if seeding_density.ndim != 1:
            raise ValueError(
                "seeding_density must be 1D; got shape"
                f" {seeding_density.shape}."
            )

        self.publish(topic=topic, message=seeding_density)

    def stop(self) -> None:
        """Stops the image publisher node."""
        if self.stopping:
            return
        self._summary_logger.info("Stopping image publisher node...")
        self.stopping = True
        self._camera_running = False

        if self._camera_worker:
            self._camera_worker.join(timeout=1.0)
            if self._camera_worker.is_alive():
                self._summary_logger.warning(
                    "Camera worker did not stop within timeout."
                )

        try:
            # Stop the camera (which also stops its laser, if any)
            self.camera.close()

            self._summary_logger.info(
                f"Image publisher node '{self.name}' stopped successfully."
            )

        except Exception as e:
            self._summary_logger.error(f"Failed to stop ImagePublisher: {e}")

        # The worker has stopped feeding it: save the open clip, if any.
        if self._episode_video is not None:
            self._episode_video.close()

    def _build_episode_video(self, camera_fps: float) -> EpisodeVideo | None:
        """The per-episode PIV video the ``video`` config enables, or None.

        Args:
            camera_fps: The camera's frame rate.

        Returns:
            The video, or None when it is not enabled.

        Raises:
            ValueError: If the video is enabled without ``video.dir``.
        """
        video = dict(self.config.get("video") or {})
        if not video.get("enabled", False):
            return None
        if not video.get("dir"):
            raise ValueError(
                "The PIV video needs video.dir, the folder the experiment "
                "records into, and this experiment does not set it."
            )
        return EpisodeVideo(
            video_dir=str(video["dir"]),
            decimation=video.get("decimation", 2),
            scale=float(video.get("scale", 0.5)),
            camera_fps=camera_fps,
            logger=self._summary_logger,
        )

    def on_cmd(self, cmd_dict: dict) -> None:
        """Handle a command, opening and closing the PIV video's clips.

        Args:
            cmd_dict: The command, as received.
        """
        super().on_cmd(cmd_dict)
        if self._episode_video is None:
            return
        command = cmd_dict.get("command")
        if command == "start_episode":
            self._episode_video.start(self.episode_number)
        elif command == "stop_episode":
            self._episode_video.stop()

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        """Handle image-publisher specific commands.

        Args:
            cmd: The command to handle.
        """
        self._summary_logger.debug(
            f"Node '{self.name}' received command: {cmd.command}"
        )

        if cmd.command == "reset_state":
            # The ground-truth flow path is stateless: nothing to reset.
            if self.pub_flow and not self._ground_truth_flow:
                flow_input_width = int(
                    self.config.get(
                        "flow_input_width", self.example_img.shape[1]
                    )
                )
                flow_input_height = int(
                    self.config.get(
                        "flow_input_height", self.example_img.shape[0]
                    )
                )
                flow_example_img = ensure_shape(
                    self.example_img,
                    target_height=flow_input_height,
                    target_width=flow_input_width,
                )
                example_img = jax.device_put(
                    flow_example_img.astype(np.float32)
                )[jnp.newaxis, ...]
                self.key, subkey = jax.random.split(self.key)
                self.ff_estimator_state = self.ff_create_state_fn(
                    example_img, subkey
                )
            if self.pub_seeding_density:
                seeding_input_width = int(
                    self.config.get(
                        "seeding_input_width", self.example_img.shape[1]
                    )
                )
                seeding_input_height = int(
                    self.config.get(
                        "seeding_input_height", self.example_img.shape[0]
                    )
                )
                seeding_example_img = ensure_shape(
                    self.example_img,
                    target_height=seeding_input_height,
                    target_width=seeding_input_width,
                )
                example_imgs = jax.device_put(
                    jnp.stack(
                        [seeding_example_img, seeding_example_img], axis=0
                    ).astype(np.float32)
                )
                self.key, subkey = jax.random.split(self.key)
                self.seeding_estimator_state = self.seeding_create_state_fn(
                    example_imgs, subkey
                )

            self.ready()
            return

        raise ValueError(
            f"Received invalid command: {cmd.command}. "
            f"Valid commands are: {BASE_VALID_CMDS + VALID_CMDS}"
        )

    def set_loggers(
        self,
    ) -> None:
        """Set the loggers for the ImagePublisher and its internal camera."""
        summary, episodic = get_loggers()
        if summary is not None and episodic is not None:
            self._summary_logger = summary
            self._episodic_logger = episodic
        else:
            self._summary_logger = gg.get_logger(
                "flowgames.vision.publisher",
                scope="flowgames.vision.publisher",
                with_metrics=True,
            )
            self._episodic_logger = self._summary_logger

        # Also set loggers on internal components if they exist
        if hasattr(self, "camera"):
            self.camera.set_loggers()

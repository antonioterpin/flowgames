"""Module to publish images from the camera."""

import threading
from typing import Any

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
from flowgym import Estimator
from flowgym.flow.postprocess import resize_flow
from flowgym.make import make_estimator
from tinyros import TinyNetworkConfig

from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import (
    get_loggers,
)
from flowgames.vision.camera import CameraConfig, get_camera
from flowgames.vision.hw.laser import Laser, LaserStatus
from flowgames.vision.utils import ensure_shape

general_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None

VALID_CMDS = [
    "reset_state",  # reset state of flow estimator and/or seeding density estimator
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
            config: Configuration dictionary for the camera and laser.
            pub_images: Whether to publish images.
            pub_flow: Whether to publish flow information.
            pub_seeding_density: Whether to publish seeding density information.
            autostart: Whether to start publishing images immediately.
            key: jnp.ndarray | None = None,
                Optional JAX random key for stochastic operations.
        """
        self.set_loggers()
        assert (
            general_logger is not None
        ), "general_logger is None in ImagePublisher __init__"
        general_logger.info(f"Initializing for node {name}.")

        # Basic fields
        self.name = name
        self.network_config = network_config
        self.config = config
        self.info_topic = config["info_topic"]
        self.episode_number = config["first_episode_number"]
        self.pub_images = pub_images
        self.pub_flow = pub_flow
        self.pub_seeding_density = pub_seeding_density
        self.warmup_iters = int(self.config.get("warmup_iters", 5))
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

        # Laser status
        self.laser_status = LaserStatus.ENABLE

        # Initialize the TinyNode
        if self.pub_images:
            self.image_width = int(self.config["image_width"])
            self.image_height = int(self.config["image_height"])
        if self.pub_flow:
            self.flow_width = int(self.config["flow_width"])
            self.flow_height = int(self.config["flow_height"])

        # Create a new instance of the laser class
        self.laser = Laser(
            self.config["laser_port"],
            self.config["laser_name"],
            self.config["laser_baud_rate"],
        )

        # Start receiving images
        camera_config = CameraConfig.from_config(
            config=self.config["camera_config"]
        )
        self.camera = get_camera(camera_config=camera_config)
        self.camera.register_callbacks(self)

        # Create an example image for estimator initialization
        H, W = camera_config.image_height, camera_config.image_width
        self.example_img = np.zeros((H, W), dtype=np.uint8)

        self._init_flow_estimator(self.example_img)
        self._init_seeding_density_estimator(self.example_img)

        general_logger.info(
            f"Initialization completed for node {name} with params {self.config}."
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
        assert general_logger is not None, "general_logger is None in start"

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
        general_logger.info("Started camera acquisition worker.")

    def _camera_read_loop(self) -> None:
        """Continuously read images from camera and keep latest pair in memory."""
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in _camera_read_loop"
        self.start_laser()
        counter = 0
        while self._camera_running and not self.stopping:
            counter += 1
            try:
                image1 = self.camera.grab_image()
                image2 = self.camera.grab_image()
            except Exception as e:
                if self._camera_running and not self.stopping:
                    episodic_logger.warning(
                        f"Camera worker failed to grab image pair number {counter}: {e}"
                    )
                continue

            if image1 is None or image2 is None:
                episodic_logger.warning(
                    f"Camera worker failed to grab image pair number {counter}: "
                    f"image1 is {'not ' if image1 is not None else ''}None, "
                    f"image2 is {'not ' if image2 is not None else ''}None."
                )
                continue

            with self._camera_lock:
                self._latest_image_pair = (image1, image2)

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

        assert (
            general_logger is not None
        ), "general_logger is None in _init_flow_estimator"
        general_logger.info("Initializing flow estimator...")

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

        # Convert to jax array
        example_img = jax.device_put(example_img.astype(np.float32))[
            jnp.newaxis, ...
        ]
        image_shape = example_img.shape

        # Compute the flow shape (if in the postprocess or preprocess steps there is a resize,
        # use that shape for the flow estimator output)
        # NOTE: this works if the process produce a flow field
        # of the same shape as the input image and the resize of the flow is applied
        # as first postprocess step, otherwise this can break for e.g. temporal smoothing
        # because it would combine flow fields of different shapes.
        cfg = ff_estimator_config.get("config", {})
        flow_shape = (1, image_shape[1], image_shape[2], 2)
        postprocess_steps = cfg.get("postprocess", [])
        preprocess_steps = cfg.get("preprocess", [])
        for step in preprocess_steps:
            if step["name"] == "resize_image":
                flow_shape = (
                    1,
                    step["target_height"],
                    step["target_width"],
                    2,
                )
                break
        for step in postprocess_steps:
            if step["name"] == "resize_flow":
                flow_shape = (
                    1,
                    step["target_height"],
                    step["target_width"],
                    2,
                )
                break

        # Create the flow field estimator
        trained_state, create_state_fn, compute_estimate_fn, model = (
            make_estimator(
                estimator_config=ff_estimator_config,
                image_shape=image_shape,
                estimate_shape=flow_shape,
            )
        )

        self.ff_estimator_trained_state = trained_state
        if create_state_fn is None:
            raise RuntimeError(
                "Failed to create flow field estimator functions."
            )
        self.ff_create_state_fn = create_state_fn
        self.key, subkey = jax.random.split(self.key)
        self.ff_estimator_state = create_state_fn(example_img, subkey)
        self.ff_preprocess_fn = lambda img: self._apply_preprocess(
            img, model=model
        )
        compute_flow_fn = lambda img1, img2, state: self._compute_flow(
            img1,
            img2,
            state,
            compute_estimate_fn=compute_estimate_fn,
            estimator_trained_state=trained_state,
            preprocess_fn=self.ff_preprocess_fn,
        )
        self.ff_jit_enabled = bool(cfg.get("jit", True))
        if self.ff_jit_enabled:
            self._compute_flow_fn = jax.jit(compute_flow_fn)
        else:
            self._compute_flow_fn = compute_flow_fn

        # Warm up JIT flow path
        warmup_image = example_img[0]
        for _ in range(self.warmup_iters):
            _ = self.compute_flow(warmup_image, warmup_image)

        general_logger.info("Flow estimator initialized successfully.")

    def _init_seeding_density_estimator(self, example_img: np.ndarray) -> None:
        """Initializes the seeding density estimator.

        Args:
            example_img: An example image from the camera for shape inference.
        """
        if not self.pub_seeding_density:
            return

        assert (
            general_logger is not None
        ), "general_logger is None in _init_seeding_density_estimator"
        general_logger.info("Initializing seeding density estimator...")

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
        compute_seeding_density_fn = (
            lambda img1, img2, state: self._compute_seeding_density(
                img1,
                img2,
                state,
                compute_estimate_fn=compute_estimate_fn,
                estimator_trained_state=trained_state,
            )
        )
        self.seeding_jit_enabled = bool(seeding_cfg.get("jit", True))
        if self.seeding_jit_enabled:
            self._compute_seeding_density_fn = jax.jit(
                compute_seeding_density_fn
            )
        else:
            self._compute_seeding_density_fn = compute_seeding_density_fn

        # Warm up JIT seeding path
        warmup_image = example_imgs[0]
        for _ in range(self.warmup_iters):
            _ = self.compute_seeding_density(warmup_image, warmup_image)

        general_logger.info(
            "Seeding density estimator initialized successfully."
        )

    def get_images(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Get the latest image pair captured by the background camera worker.

        Returns:
            A tuple of two images (image1, image2). If one of the images could not be grabbed,
            None is returned in its place.
        """
        with self._camera_lock:
            if self._latest_image_pair is None:
                return None, None
            image1, image2 = self._latest_image_pair
            return image1, image2

    @staticmethod
    def _compute_flow(
        image1: jnp.ndarray,
        image2: jnp.ndarray,
        estimator_state: dict[str, Any],
        *,
        compute_estimate_fn: Any,
        estimator_trained_state: Any,
        preprocess_fn: Any,
    ) -> tuple[jnp.ndarray, dict[str, Any]]:
        """Compute optical flow and return updated estimator state."""
        image1 = image1[jnp.newaxis, ...]
        image2 = image2[jnp.newaxis, ...]

        image1 = preprocess_fn(image1)

        estimator_state["images"] = (
            estimator_state["images"].at[:, -1, ...].set(image1)
        )
        next_state, _ = compute_estimate_fn(
            image2,
            estimator_state,
            estimator_trained_state,
        )
        flow = next_state["estimates"][:, -1]
        return flow[0], next_state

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

        if not isinstance(image1, jax.Array) or not isinstance(
            image2, jax.Array
        ):
            raise ValueError("image1 and image2 must be jax arrays.")

        flow, next_state = self._compute_flow_fn(
            image1,
            image2,
            self.ff_estimator_state,
        )
        self.ff_estimator_state = next_state

        if not flow.shape == (self.flow_height, self.flow_width, 2):
            flow, _, _ = resize_flow(
                flow[jnp.newaxis, ...],
                target_height=self.flow_height,
                target_width=self.flow_width,
            )

        return flow[0]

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
                "Seeding density publishing is disabled but compute_seeding_density was called."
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

    def publish_images(self, *, topic: str, image_pair: np.ndarray) -> None:
        """Rescale/pack and publish an image pair.

        Expects image_pair shape (H,W,2).

        Args:
            topic: The topic to publish to.
            image_pair: The image pair to publish.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in publish_images"
        if not self.pub_images:
            episodic_logger.warning(
                "Image publishing is disabled; but publish_images was called."
            )
            return

        if image_pair.ndim != 3 or image_pair.shape[-1] != 2:
            raise ValueError(
                f"image_pair must have shape (H, W, 2); got {image_pair.shape}."
            )

        # Scale the image pair using image height/width if needed
        image_pair = ensure_shape(
            image_pair,
            target_height=self.image_height,
            target_width=self.image_width,
        )
        self.publish(topic=topic, message=image_pair)

    def publish_flow(self, *, topic: str, flow: np.ndarray) -> None:
        """Rescale/pack and publish flow.

        Expects flow shape (H, W, 2).

        Args:
            topic: The topic to publish to.
            flow: The flow to publish.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in publish_flow"
        if not self.pub_flow:
            episodic_logger.warning(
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

    def publish_seeding_density(
        self, *, topic: str, seeding_density: np.ndarray
    ) -> None:
        """Rescale/pack and publish seeding density.

        Expects seeding_density shape (1,).

        Args:
            topic: The topic to publish to.
            seeding_density: The seeding density to publish.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in publish_seeding_density"
        if not self.pub_seeding_density:
            episodic_logger.warning(
                "Seeding density publishing is disabled; but publish_seeding_density was called."
            )
            return

        if seeding_density.ndim != 1:
            raise ValueError(
                f"seeding_density must be 1D; got shape {seeding_density.shape}."
            )

        self.publish(topic=topic, message=seeding_density)

    def start_laser(self) -> None:
        """Starts the laser."""
        assert (
            general_logger is not None
        ), "general_logger is None in start_laser"
        general_logger.info("Starting the laser...")
        # Send the command to the laser
        self.laser.send_command(
            self.config["laser_freq"],
            self.config["laser_ener_percent"],
            self.config["laser_interf"],
            LaserStatus.ENABLE,
        )

    def stop(self) -> None:
        """Stops the image publisher node."""
        if self.stopping:
            return
        assert general_logger is not None, "general_logger is None in stop"
        general_logger.info("Stopping image publisher node...")
        self.stopping = True
        self._camera_running = False

        if self._camera_worker:
            self._camera_worker.join(timeout=1.0)
            if self._camera_worker.is_alive():
                general_logger.warning(
                    "Camera worker did not stop within timeout."
                )

        try:
            # Stop the laser
            self.laser.close()

            # Stop the camera
            self.camera.close()

            general_logger.info(
                f"Image publisher node '{self.name}' stopped successfully."
            )

        except Exception as e:
            general_logger.error(f"Failed to stop ImagePublisher: {e}")

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        """Handle image-publisher specific commands.

        Args:
            cmd: The command to handle.
        """
        assert (
            general_logger is not None
        ), "general_logger is None in on_cmd camera publisher"
        general_logger.debug(
            f"Node '{self.name}' received command: {cmd.command}"
        )

        if cmd.command == "reset_state":
            if self.pub_flow:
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
        """Set the loggers for the ImagePublisher and its internal camera and laser."""
        global general_logger, episodic_logger
        _general_logger, _episodic_logger = get_loggers()
        if _general_logger is not None and _episodic_logger is not None:
            general_logger = _general_logger
            episodic_logger = _episodic_logger
        else:
            general_logger = gg.get_logger(
                "flowgames.vision.publisher",
                scope="flowgames.vision.publisher",
                with_metrics=True,
            )
            episodic_logger = general_logger

        # Also set loggers on internal components if they exist
        if hasattr(self, "camera"):
            self.camera.set_loggers()
        if hasattr(self, "laser"):
            self.laser.set_loggers()

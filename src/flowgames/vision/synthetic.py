"""Simulated camera driven by flow fields or material particle positions."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
from synthpix.data_generate import generate_images_from_flow
from synthpix.generate import img_gen_from_data
from synthpix.types import ImageGenerationSpecification

from flowgames.utils import advance_periodic_deadline
from flowgames.vision.camera import Camera, CameraConfig

_EPS = 1e-8


def _make_initial_flow(kind: str, shift: float, h: int, w: int) -> np.ndarray:
    """Build a static flow field (H, W, 2) for a self-contained sim camera.

    Args:
        kind: ``"vortex"`` (Gaussian-enveloped swirl) or ``"uniform"`` (shift
            in x).
        shift: Peak displacement magnitude in pixels.
        h: Flow field height.
        w: Flow field width.

    Returns:
        Flow field (H, W, 2), dtype float32.
    """
    flow = np.zeros((h, w, 2), dtype=np.float32)
    if kind == "uniform":
        flow[..., 0] = shift
        return flow
    if kind == "vortex":
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = h / 2.0, w / 2.0
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) + _EPS
        envelope = shift * np.exp(-(r**2) / (2 * (min(h, w) / 6.0) ** 2))
        flow[..., 0] = -(y - cy) / r * envelope
        flow[..., 1] = (x - cx) / r * envelope
        return flow
    raise ValueError(f"Unknown initial_flow kind: {kind}")


class CameraSim(Camera):
    """Render flow-generated pairs or externally advected particle exposures.

    Acquisition waits until a flow field or particle exposure is available.
    """

    hw: bool = False

    def __init__(
        self,
        config: CameraConfig,
    ) -> None:
        """Initializes the simulated camera.

        Args:
            config: The configuration for the camera.

        Raises:
            ValueError: If ``sim_config`` is missing, or if its frame window
                does not fit inside the particle field the generator renders.
        """
        super().__init__(config)
        if (
            not isinstance(config.sim_config, (str, dict))
            or not config.sim_config
        ):
            raise ValueError("CameraSim requires a valid sim_config.")
        if isinstance(config.sim_config, str):
            self._cfg = gg.load_configuration(config.sim_config)
        else:
            self._cfg = config.sim_config

        self._key = jax.random.PRNGKey(self._cfg.get("seed", 0))

        # The generator renders a particle field of position_bounds and reads
        # an image_shape window out of it at img_offset. The camera owns the
        # defaults: a field scene_scale times the frame, with the window
        # centred, so the frame carries the same particle statistics at every
        # shape. Explicit values win.
        self._cfg = dict(self._cfg)
        _frame = self._cfg.get("image_shape", (256, 256))
        _scene = int(self._cfg.get("scene_scale", 2))
        _bounds = self._cfg.setdefault(
            "position_bounds",
            [_scene * int(_frame[0]), _scene * int(_frame[1])],
        )
        self._cfg.setdefault(
            "img_offset",
            [
                (int(_bounds[0]) - int(_frame[0])) // 2,
                (int(_bounds[1]) - int(_frame[1])) // 2,
            ],
        )

        _spec, _mask, _histogram = self._build_generation_spec()
        image_shape = _spec.image_shape
        self._image_h = image_shape[0]
        self._image_w = image_shape[1]
        self._position_bounds: tuple[int, int] = (
            int(_bounds[0]),
            int(_bounds[1]),
        )
        # The generator renders the particle field at position_bounds and cuts
        # image_shape out of it at img_offset. An out-of-bounds cut is clamped
        # by the slice, so the frame would silently come back smaller than the
        # camera advertises and be resized back up downstream.
        for axis, name in enumerate(("height", "width")):
            if image_shape[axis] + _spec.img_offset[axis] > (
                self._position_bounds[axis]
            ):
                raise ValueError(
                    f"Simulated camera {name} {image_shape[axis]} at offset "
                    f"{_spec.img_offset[axis]} does not fit in the "
                    f"{self._position_bounds[axis]} particle field: raise "
                    "position_bounds or lower img_offset."
                )
        self._lock = threading.Lock()
        self._flow_field: jnp.ndarray | None = None
        # Unbatched numpy copy of the current flow, kept as one stable object
        # per set_flow_field call: ground_truth_flow consumers cache by
        # identity, so it must not be rebuilt per call.
        self._flow_field_np: np.ndarray | None = None
        self._pending_second: np.ndarray | None = None
        self._particle_image: np.ndarray | None = None
        self._closed = False
        # Keep compilation local to the camera so rendering cannot root a
        # closed camera in a shared cache of static self arguments.
        self._render_particles = jax.jit(
            self._render_particles, static_argnames=("diameter", "periodic")
        )

        # Self-pacing: emit image pairs at ``frame_rate`` Hz (with optional
        # uniform jitter), like a real camera. This paces the launcher loop by
        # the grab -- so the sim yields the CPU instead of free-running -- and
        # makes the pipeline sensor-paced. 0 disables pacing (free-running).
        self._frame_rate = float(self._cfg.get("frame_rate", 0.0))
        self._frame_jitter_s = float(self._cfg.get("frame_jitter_s", 0.0))
        # Next point on the absolute pacing grid; 0.0 = the first pair is
        # due immediately (the grid anchors on its completion).
        self._next_pair_deadline: float = 0.0

        # Pre-generated pair pool: grab_image cycles through it instead of
        # running the GPU generator per frame (flow estimation stays live).
        self._n_pregen = int(self._cfg.get("pregenerate_pairs", 0))
        self._pregen_pairs: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._pregen_idx = 0

        self._gen_img = jax.jit(
            lambda key, ff: generate_images_from_flow(
                key=key,
                flow_field=ff,
                parameters=_spec,
                position_bounds=self._position_bounds,
                flow_field_res_x=float(self._cfg.get("flow_field_res_x", 1)),
                flow_field_res_y=float(self._cfg.get("flow_field_res_y", 1)),
                mask=_mask,
                histogram=_histogram,
            )
        )

        # Optional self-contained flow: lets the sim camera run standalone
        # (no external flow source) for plumbing tests -- a static known flow
        # so grab_image() never blocks. Real hardware ignores this.
        initial_flow = self._cfg.get("initial_flow")
        if initial_flow is not None:
            self.set_flow_field(
                _make_initial_flow(
                    str(initial_flow.get("kind", "vortex")),
                    float(initial_flow.get("shift", 4.0)),
                    self._image_h,
                    self._image_w,
                )
            )

        if self._n_pregen > 0:
            self._build_pregen_pool()

        self._summary_logger.info("Initialized simulated camera.")

    def _build_pregen_pool(self) -> None:
        """Generate the pair pool once so grab_image never touches the GPU."""
        with self._lock:
            ff = self._flow_field
        if ff is None:
            raise ValueError(
                "pregenerate_pairs requires a flow field at init "
                "(set initial_flow)."
            )
        pairs = []
        for _ in range(self._n_pregen):
            self._key, subkey = jax.random.split(self._key)
            imgs1, imgs2, _ = self._gen_img(subkey, ff)
            pairs.append((np.asarray(imgs1[0]), np.asarray(imgs2[0])))
        with self._lock:
            self._pregen_pairs = pairs
            self._pregen_idx = 0
        self._summary_logger.info(
            f"Pre-generated {len(pairs)} image pairs; serving from memory."
        )

    def set_flow_field(self, flow_field: np.ndarray) -> None:
        """Sets the flow field for the camera.

        Args:
            flow_field: The flow field to set.
        """
        if not isinstance(flow_field, np.ndarray):
            raise TypeError("flow_field must be a numpy array.")
        if not (flow_field.ndim == 4 and flow_field.shape[0] == 1) and not (
            flow_field.ndim == 3
        ):
            raise ValueError(
                "flow_field must have shape (1, H, W, 2) or (H, W, 2), got"
                f" {flow_field.shape}."
            )
        if flow_field.ndim == 3:
            flow_field = flow_field[np.newaxis, ...]  # add batch dim
        with self._lock:
            if self._closed:
                raise RuntimeError("CameraSim is closed.")
            self._flow_field = jax.device_put(flow_field)
            self._flow_field_np = np.array(flow_field[0])
            self._particle_image = None
            if self._pregen_pairs is not None:
                # Pool no longer matches the flow; fall back to live frames.
                self._pregen_pairs = None
                self._summary_logger.warning(
                    "Flow field updated: dropping the pre-generated pair "
                    "pool, switching to live generation."
                )

    def set_particles(
        self,
        positions: jax.Array | np.ndarray,
        *,
        diameter: float,
        intensity: float,
        periodic: bool = False,
    ) -> None:
        """Expose material particles supplied by a simulator.

        Args:
            positions: Pixel x/y coordinates, shape (N, 2), relative to the
                image window. The simulator owns seeding and advection.
            diameter: Gaussian particle diameter in pixels.
            intensity: Peak intensity before eight-bit clipping.
            periodic: Wrap positions and render copies across frame edges.

        Raises:
            ValueError: If positions, appearance or periodic halo are invalid.
            RuntimeError: If the camera has been closed.
        """
        positions = jnp.asarray(positions)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("Particle positions must have shape (N, 2)")
        if not all(np.isfinite(v) and v > 0 for v in (diameter, intensity)):
            raise ValueError("Particle diameter and intensity must be positive")
        if periodic:
            margins = [
                margin
                for bound, size, offset in zip(
                    self._position_bounds,
                    (self._image_h, self._image_w),
                    self._cfg["img_offset"],
                    strict=True,
                )
                for margin in (offset, bound - size - offset)
            ]
            if min(margins) <= 2 * int(3 * diameter / 2):
                raise ValueError("Periodic particle halo is too small")
        with self._lock:
            if self._closed:
                raise RuntimeError("CameraSim is closed.")
            self._particle_image = np.asarray(
                self._render_particles(
                    positions,
                    diameter=diameter,
                    intensity=intensity,
                    periodic=periodic,
                ),
                dtype=np.uint8,
            )
            self._pending_second = None
            self._flow_field = None
            self._flow_field_np = None
            self._pregen_pairs = None

    def _render_particles(
        self,
        positions: jax.Array,
        *,
        diameter: float,
        intensity: float,
        periodic: bool,
    ) -> jax.Array:
        if periodic:
            positions = positions % jnp.array([self._image_w, self._image_h])
            shifts = jnp.array(
                [
                    (x * self._image_w, y * self._image_h)
                    for x in (-1, 0, 1)
                    for y in (-1, 0, 1)
                ]
            )
            positions = (positions[None] + shifts[:, None]).reshape(-1, 2)
        y, x = self._cfg["img_offset"]
        image = img_gen_from_data(
            positions[:, ::-1] + jnp.array([y, x]),
            self._position_bounds,
            max_diameter=diameter,
            intensities=jnp.full((len(positions),), intensity),
            clip=False,
        )
        return jnp.round(
            jnp.clip(
                image[y : y + self._image_h, x : x + self._image_w], 0, 255
            )
        )

    def ground_truth_flow(self) -> np.ndarray:
        """The flow field the camera generates its frames from (H, W, 2).

        Sim ground truth for the zero-latency ``ground_truth`` flow
        estimator. The same object is returned until :meth:`set_flow_field`
        replaces the field, so consumers can cache derived work (e.g. a
        resize) by identity.

        Returns:
            The current flow field (H, W, 2), dtype float32.

        Raises:
            RuntimeError: If no flow field has been set yet.
        """
        with self._lock:
            if self._flow_field_np is None:
                raise RuntimeError(
                    "No flow field set yet; there is no ground truth to "
                    "serve (set initial_flow or call set_flow_field)."
                )
            return self._flow_field_np

    def grab_image(self) -> np.ndarray:
        """Generates and returns the next image from the simulated camera.

        Returns:
            np.ndarray: The generated image.
        """
        # Serve cached second image if available
        with self._lock:
            if self._closed:
                raise RuntimeError("CameraSim is closed.")
            if self._pending_second is not None:
                img2 = self._pending_second
                self._pending_second = None
                return img2

        # Wait for a flow field or externally supplied particle exposure.
        while True:
            with self._lock:
                if self._closed:
                    raise RuntimeError("CameraSim is closed.")
                if self._particle_image is not None:
                    return self._particle_image
                if self._flow_field is not None:
                    ff = self._flow_field
                    break
            time.sleep(0.001)

        # Self-pace pair generation on an absolute period grid (plus optional
        # per-pair jitter), so the camera does not free-run on the CPU and,
        # unlike a minimum-interval pace, does not drift slower by each
        # sleep's overshoot: consumers publish on their own absolute grids
        # and drop overdue slots, so a camera creeping below its nominal rate
        # starves them. A stall drops the missed grid points (no burst).
        if self._frame_rate > 0.0:
            period = 1.0 / self._frame_rate
            target = self._next_pair_deadline
            if self._frame_jitter_s > 0.0:
                target += float(
                    np.random.uniform(
                        -self._frame_jitter_s, self._frame_jitter_s
                    )
                )
            wait = target - time.perf_counter()
            if wait > 0.0:
                t0 = time.perf_counter()
                time.sleep(wait)
                overshoot = time.perf_counter() - t0 - wait
                if overshoot > 0.05:
                    self._episodic_logger.warning(
                        "grab pacing sleep overshot: requested"
                        f" {wait*1000:.1f}ms, overshot by"
                        f" {overshoot*1000:.0f}ms"
                    )
            self._next_pair_deadline = advance_periodic_deadline(
                deadline=self._next_pair_deadline,
                period=period,
                completed_at=time.perf_counter(),
            )

        # Serve from the pre-generated pool when available (no GPU work).
        with self._lock:
            if self._pregen_pairs is not None:
                img1, img2 = self._pregen_pairs[self._pregen_idx]
                self._pregen_idx = (self._pregen_idx + 1) % len(
                    self._pregen_pairs
                )
                self._pending_second = img2
                return img1

        # Advance PRNG
        self._key, subkey = jax.random.split(self._key)

        # Generate images (JAX arrays)
        imgs1, imgs2, _ = self._gen_img(subkey, ff)

        # Convert to numpy arrays
        img1 = np.asarray(imgs1[0])
        img2 = np.asarray(imgs2[0])

        with self._lock:
            self._pending_second = img2

        return img1

    def _width(self) -> int:
        return int(self._image_w)

    def _height(self) -> int:
        return int(self._image_h)

    def close(self) -> None:
        """Closes the camera connection."""
        with self._lock:
            self._closed = True
            self._flow_field = None
            self._flow_field_np = None
            self._pending_second = None
            self._particle_image = None

    def _build_generation_spec(
        self,
    ) -> tuple[
        ImageGenerationSpecification, jnp.ndarray | None, jnp.ndarray | None
    ]:
        """Creates an ImageGenerationSpecification from the configuration.

        Returns:
            A tuple containing the ImageGenerationSpecification, mask (or None),
            and histogram (or None).

        Raises:
            KeyError: If required configuration keys are missing.
        """
        # Parse mask
        mask_path = self._cfg.get("mask")
        if mask_path is not None:
            if not isinstance(mask_path, str):
                raise ValueError(
                    "mask must be a string representing the mask path."
                )
            if not os.path.isfile(mask_path):
                raise ValueError(f"Mask file {mask_path} does not exist.")
            mask_array = np.load(mask_path)
            if not np.isin(mask_array, [0, 1]).all():
                raise ValueError("Mask must only contain 0 and 1 values.")
            mask_images = jnp.array(mask_array)
        else:
            mask_images = None

        # Parse histogram
        histogram_path = self._cfg.get("histogram")

        if histogram_path is not None:
            if not isinstance(histogram_path, str):
                raise ValueError(
                    "histogram must be a string representing the histogram "
                    "path."
                )
            if not os.path.isfile(histogram_path):
                raise ValueError(
                    f"Histogram file {histogram_path} does not exist."
                )
            hist_array = np.load(histogram_path)
            histogram = jnp.array(hist_array)
        else:
            histogram = None

        try:
            gs = ImageGenerationSpecification(
                batch_size=1,
                image_shape=tuple(self._cfg.get("image_shape", (256, 256))),
                img_offset=tuple(self._cfg.get("img_offset", (128, 128))),
                seeding_density_range=tuple(
                    self._cfg.get("seeding_density_range", (0.001, 0.01))
                ),
                p_hide_img1=self._cfg.get("p_hide_img1", 0.0),
                p_hide_img2=self._cfg.get("p_hide_img2", 0.0),
                diameter_ranges=[
                    tuple(t) for t in self._cfg.get("diameter_ranges", [(1, 3)])
                ],
                diameter_var=self._cfg.get("diameter_var", 0.0),
                intensity_ranges=[
                    tuple(t)
                    for t in self._cfg.get("intensity_ranges", [(50, 255)])
                ],
                intensity_var=self._cfg.get("intensity_var", 0.0),
                rho_ranges=[
                    tuple(t) for t in self._cfg.get("rho_ranges", [(-0.1, 0.1)])
                ],
                rho_var=self._cfg.get("rho_var", 0.0),
                dt=self._cfg.get("dt", 1.0),
                noise_uniform=self._cfg.get("noise_uniform", 0.0),
                noise_gaussian_mean=self._cfg.get("noise_gaussian_mean", 0.0),
                noise_gaussian_std=self._cfg.get("noise_gaussian_std", 0.0),
            )
            return gs, mask_images, histogram
        except KeyError as e:
            raise KeyError(
                f"Missing key in configuration: {e}. "
                "Please check the configuration file using the "
                "synthpix.sanity script."
            ) from e

    def on_flow_field(self, flow_field: np.ndarray) -> None:
        """Callback for flow field messages.

        Args:
            flow_field: The received flow field.
        """
        self.set_flow_field(flow_field)

    def get_callbacks(self) -> dict[str, Callable]:
        """Get the callback functions for the simulated camera.

        Returns:
            dict[str, Callable]: A dictionary of callback functions.
        """
        return {"on_flow_field": self.on_flow_field}

    def _set_loggers(self) -> None:
        """Set up the summary and episodic loggers for the camera."""

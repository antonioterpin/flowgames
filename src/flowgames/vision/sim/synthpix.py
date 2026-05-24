"""Simulated camera implementation driven by externally-provided flow fields."""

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
from synthpix.types import ImageGenerationSpecification

from flowgames.vision.camera import Camera, CameraConfig

general_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


class CameraSim(Camera):
    """Camera that produces images from a provided flow field.

    Contract:
      - flow_field starts as None
      - grab_image blocks until flow_field is set at least once
    """

    hw: bool = False

    def __init__(
        self,
        config: CameraConfig,
    ) -> None:
        """Initializes the simulated camera.

        Args:
            config: The configuration for the camera.
        """
        super().__init__(config)
        assert (
            general_logger is not None
        ), "general_logger is None in CameraSim __init__"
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
        _spec, _mask, _histogram = self._build_generation_spec()
        image_shape = _spec.image_shape
        self._image_h = image_shape[0]
        self._image_w = image_shape[1]
        self._lock = threading.Lock()
        self._flow_field: jnp.ndarray | None = None
        self._pending_second: np.ndarray | None = None
        self._closed = False

        self._gen_img = jax.jit(
            lambda key, ff: generate_images_from_flow(
                key=key,
                flow_field=ff,
                parameters=_spec,
                position_bounds=tuple(
                    self._cfg.get("position_bounds", (512, 512))
                ),
                flow_field_res_x=float(self._cfg.get("flow_field_res_x", 1)),
                flow_field_res_y=float(self._cfg.get("flow_field_res_y", 1)),
                mask=_mask,
                histogram=_histogram,
            )
        )
        general_logger.info("Initialized simulated camera.")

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
                f"flow_field must have shape (1, H, W, 2) or (H, W, 2), got {flow_field.shape}."
            )
        if flow_field.ndim == 3:
            flow_field = flow_field[np.newaxis, ...]  # add batch dim
        with self._lock:
            if self._closed:
                raise RuntimeError("CameraSim is closed.")
            self._flow_field = jax.device_put(flow_field)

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

        # Wait for first flow field
        while True:
            with self._lock:
                if self._closed:
                    raise RuntimeError("CameraSim is closed.")
                if self._flow_field is not None:
                    ff = self._flow_field
                    break
            time.sleep(0.001)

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
            self._pending_second = None

    def _build_generation_spec(
        self,
    ) -> tuple[
        ImageGenerationSpecification, jnp.ndarray | None, jnp.ndarray | None
    ]:
        """Creates an ImageGenerationSpecification from the configuration.

        Returns:
            A tuple containing the ImageGenerationSpecification, mask (or None), and histogram (or None).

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
        """Set up the general and episodic loggers for the camera."""
        global general_logger, episodic_logger
        general_logger, episodic_logger = self.get_loggers()
        assert (
            general_logger is not None
        ), "general_logger is None in CameraSim _set_loggers"
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in CameraSim _set_loggers"

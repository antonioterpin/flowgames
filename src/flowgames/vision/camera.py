"""Camera base class."""

import importlib
from abc import abstractmethod
from dataclasses import dataclass

import goggles as gg
import numpy as np

from flowgames.component import Component, warn_unknown_config_keys
from flowgames.logging import (
    get_loggers,
)
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.vision.utils import is_int

CAMERA_MODELS = {
    "optolution": (
        "flowgames.vision.hw.optolution",
        "OptolutionCamera",
    ),
}


@dataclass(frozen=True)
class CameraConfig(gg.PrettyConfig):
    """Configuration for the Camera."""

    camera_model: str = "optolution"
    buffer_size: int = 10
    frame_rate: int = 100
    image_width: int | None = 256  # None -> full sensor width
    image_height: int | None = 256  # None -> full sensor height
    offset_x: int = 0
    offset_y: int = 0
    homography: list | np.ndarray | None = None
    pixel_format: str = "Mono8"
    triggered_mode: bool = True
    device: str = "/dev/video0"
    rotate: int = 0
    sim_config: str | dict = ""

    def __post_init__(self) -> None:
        """Validate the CameraConfig fields."""
        if self.camera_model not in CAMERA_MODELS:
            raise ValueError(
                f"Unsupported camera model: {self.camera_model}. "
                f"Supported models are: {list(CAMERA_MODELS.keys())}"
            )
        if not is_int(self.buffer_size) or self.buffer_size <= 0:
            raise ValueError("Invalid buffer size.")
        # None means "use the full sensor" (the hw camera resolves it to the
        # max width/height); calibration relies on this to find the crop.
        if self.image_width is not None and (
            not is_int(self.image_width)
            or self.image_width <= 0
            or self.image_width % 4 != 0
        ):
            raise ValueError("Invalid image width.")
        if self.image_height is not None and (
            not is_int(self.image_height) or self.image_height <= 0
        ):
            raise ValueError("Invalid image height.")
        if not is_int(self.offset_x) or self.offset_x < 0:
            raise ValueError("Invalid offset x.")
        if not is_int(self.offset_y) or self.offset_y < 0:
            raise ValueError("Invalid offset y.")
        if not isinstance(self.pixel_format, str):
            raise ValueError("Invalid pixel format.")
        if not isinstance(self.triggered_mode, bool):
            raise ValueError("Invalid triggered mode flag.")
        if not isinstance(self.rotate, int) or self.rotate not in [
            0,
            90,
            180,
            270,
        ]:
            raise ValueError("Invalid rotation angle.")


@dataclass(frozen=True)
class TriggeredCameraConfig(CameraConfig):
    """Config for a laser-triggered camera (e.g. Optolution).

    Adds the laser the camera owns and drives. Only cameras that need
    illumination use this; the base CameraConfig stays laser-free.
    """

    detect_laser_port: bool = False
    laser_port: str = "/dev/ttyUSB0"
    laser_name: str = "laser"
    laser_baud_rate: int = 9600
    laser_freq: int = 1
    laser_ener_percent: int = 50
    laser_interf: int = 0

    def __post_init__(self) -> None:
        """Validate the triggered camera configuration."""
        super().__post_init__()
        if not isinstance(self.laser_port, str) or not self.laser_port:
            raise ValueError("'laser_port' must be a non-empty string.")
        if not isinstance(self.laser_name, str) or not self.laser_name:
            raise ValueError("'laser_name' must be a non-empty string.")


# Per-model camera config class (defaults to the base CameraConfig).
_CAMERA_CONFIG_CLASSES: dict[str, type[CameraConfig]] = {
    "optolution": TriggeredCameraConfig,
}


def get_camera_config_from_dict(config_dict: dict) -> CameraConfig:
    """Parse a camera config dict as the class the selected backend consumes.

    The base config is read first for ``camera_model``, then the dict is
    re-parsed as the class the backend will consume. On hardware that is the
    model's config class (e.g. a TriggeredCameraConfig for the laser-triggered
    Optolution). In simulation it is the base CameraConfig: the simulated
    camera drives no laser or trigger, so the model's hardware-only fields are
    carried by the same dict but neither parsed nor validated.

    This parses the nested ``camera_config`` block of the vision launcher
    config. Unknown keys are warned about against the model's class on either
    backend (``PrettyConfig.from_config`` would drop them silently, leaving
    the default in force), so a hardware-only key never warns in simulation.
    """
    base = CameraConfig.from_config(config_dict)
    model_cls = _CAMERA_CONFIG_CLASSES.get(base.camera_model, CameraConfig)
    config_cls = model_cls if RUN_ON_HARDWARE else CameraConfig
    camera_config = config_cls.from_config(config_dict)
    warn_unknown_config_keys(
        config_dict,
        model_cls,
        scope="flowgames.vision.camera",
        subject=f"{base.camera_model} camera",
    )
    return camera_config


class Camera(Component):
    """Base class for camera objects."""

    hw: bool = RUN_ON_HARDWARE

    def __init__(self, config: CameraConfig) -> None:
        """Initializes the camera.

        Args:
            config: The configuration for the camera.
        """
        self.set_loggers()
        self._summary_logger.info(f"Initializing camera with config: {config}")

    def start(self) -> None:
        """Set up before the read loop starts. Default is a no-op."""

    @abstractmethod
    def grab_image(self) -> np.ndarray | None:
        """Grabs an image from the camera.

        Returns:
            np.ndarray | None: The grabbed image or None if it failed.
        """
        pass

    @property
    def width(self) -> int:
        """Returns the width of the image.

        Returns:
            int: The width of the image.
        """
        return self._width()

    @abstractmethod
    def _width(self) -> int:
        """Returns the width of the image.

        Returns:
            int: The width of the image.
        """
        pass

    @property
    def height(self) -> int:
        """Returns the height of the image.

        Returns:
            int: The height of the image.
        """
        return self._height()

    @abstractmethod
    def _height(self) -> int:
        """Returns the height of the image.

        Returns:
            int: The height of the image.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Closes the camera connection."""
        pass

    @abstractmethod
    def _set_loggers(self) -> None:
        """Set the loggers for the camera."""
        pass

    def set_loggers(
        self,
    ) -> None:
        """Set the loggers for the camera."""
        summary, episodic = get_loggers()
        if summary is not None and episodic is not None:
            self._summary_logger = summary
            self._episodic_logger = episodic
        else:
            self._summary_logger = gg.get_logger(
                "flowgames.vision.camera",
                scope="flowgames.vision.camera",
                with_metrics=True,
            )
            self._episodic_logger = self._summary_logger
        self._set_loggers()

    def get_loggers(
        self,
    ) -> tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
        """Get the loggers for the camera.

        Returns:
            tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
                The summary and episodic loggers.
        """
        return self._summary_logger, self._episodic_logger


@dataclass
class _CameraState:
    """Mutable process-local holder for the lazily constructed camera."""

    instance: Camera | None = None


_camera_state = _CameraState()


def get_camera(camera_config: CameraConfig) -> Camera:
    """Gets the singleton camera instance.

    Args:
        camera_config:
            The configuration for the camera.

    Returns:
        Camera: The singleton camera instance.
    """
    if _camera_state.instance is None:
        summary, _ = get_loggers()
        if summary is None:
            summary = gg.get_logger(
                "flowgames.vision.camera",
                scope="flowgames.vision.camera",
                with_metrics=True,
            )
        if RUN_ON_HARDWARE:
            module_path, class_name = CAMERA_MODELS[camera_config.camera_model]
            camera_module = importlib.import_module(module_path)
            camera_class = getattr(camera_module, class_name)
            _camera_state.instance = camera_class(camera_config)
            assert (
                _camera_state.instance is not None
            ), f"{class_name} returned no camera in get_camera"
            summary.debug(
                f"Running on hardware: using {camera_config.camera_model}."
            )
        else:
            # CameraSim subclasses Camera from this module, so importing it
            # at module scope would be circular; it also pulls in JAX, which
            # the hardware path must not load.
            from flowgames.vision.sim.synthpix import (  # noqa: PLC0415
                CameraSim,
            )

            _camera_state.instance = CameraSim(camera_config)
            summary.debug("Running in simulation: using CameraSim.")
    assert (
        _camera_state.instance is not None
    ), "Camera construction completed without storing an instance."
    return _camera_state.instance

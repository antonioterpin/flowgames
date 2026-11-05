"""Shared camera settings and supported acquisition models."""

from dataclasses import dataclass

import goggles as gg
import numpy as np

from flowgames.vision.utils import is_int

CAMERA_MODELS = {
    "optolution": (
        "flowgames.vision.optolution.hw.camera",
        "OptolutionCamera",
    ),
    "network": (
        "flowgames.vision.network.hw.camera",
        "NetworkCamera",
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

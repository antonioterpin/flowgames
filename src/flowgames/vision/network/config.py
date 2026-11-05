"""Network-camera acquisition and episode recording settings."""

from dataclasses import dataclass

from flowgames.validation import is_number
from flowgames.vision.config import CameraConfig
from flowgames.vision.utils import is_int


@dataclass(frozen=True)
class NetworkCameraConfig(CameraConfig):
    """Network video acquisition through ffmpeg.

    Frames are decoded at ``frame_rate`` and resized to the configured
    dimensions. Acquisition discards the first ``skip_s`` seconds after each
    connection. ``timeout_s`` bounds the frame wait and should exceed the
    stream's keyframe interval. ``reconnect_s`` sets the reconnect delay.
    Setting ``video_dir`` records each episode as ``<episode>.mp4``.
    """

    url: str = ""
    timeout_s: float = 10.0
    skip_s: float = 1.0
    reconnect_s: float = 2.0
    video_dir: str = ""
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    probe_size_bytes: int = 500_000
    analyze_duration_s: float = 0.5
    stop_timeout_s: float = 2.0
    clip_flush_s: float = 2.0
    clip_timeout_s: float = 60.0
    frame_rate: int = 1
    image_width: int | None = None
    image_height: int | None = None

    def __post_init__(self) -> None:
        """Validate the network camera configuration."""
        super().__post_init__()
        if not isinstance(self.url, str) or not self.url:
            raise ValueError(
                f"'url' must name the camera's stream, got {self.url!r}."
            )
        if not isinstance(self.video_dir, str):
            raise ValueError(
                "'video_dir' must be a folder's path, or empty for no video,"
                f" got {self.video_dir!r}."
            )
        for name in ("ffmpeg", "ffprobe"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{name}' must name an executable.")
        if (
            not is_number(self.probe_size_bytes)
            or not isinstance(self.probe_size_bytes, int)
            or self.probe_size_bytes < 32
        ):
            raise ValueError("'probe_size_bytes' must be an integer >= 32.")
        for name in ("timeout_s", "stop_timeout_s", "clip_timeout_s"):
            value = getattr(self, name)
            if not is_number(value) or value <= 0:
                raise ValueError(f"'{name}' must be a positive finite time.")
        for name in (
            "skip_s",
            "reconnect_s",
            "analyze_duration_s",
            "clip_flush_s",
        ):
            value = getattr(self, name)
            if not is_number(value) or value < 0:
                raise ValueError(
                    f"'{name}' must be a time of 0 or more, got {value!r}."
                )
        if (
            not is_number(self.frame_rate)
            or not is_int(self.frame_rate)
            or self.frame_rate < 1
        ):
            raise ValueError(
                "'frame_rate' must be a whole number of frames a second, at "
                f"least 1, got {self.frame_rate!r}."
            )
        if self.image_width is None or self.image_height is None:
            raise ValueError(
                "'image_width' and 'image_height' must be given: each frame "
                "is scaled to them."
            )
        if self.pixel_format != "Mono8":
            raise ValueError(
                "'pixel_format' must be 'Mono8': frames are decoded to "
                f"greyscale, got {self.pixel_format!r}."
            )

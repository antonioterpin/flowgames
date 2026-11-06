"""Network-camera acquisition and episode recording settings."""

from dataclasses import dataclass

import goggles as gg

from flowgames.validation import is_number


@dataclass(frozen=True)
class NetworkRecordingConfig(gg.PrettyConfig):
    """Network video acquisition through ffmpeg.

    Image mode decodes at ``frame_rate`` and the configured dimensions,
    discarding ``skip_s`` after each connection. Setting ``video_dir`` selects
    packet recording with episode clips named ``<episode>.mp4``; the source
    rate and dimensions are preserved. ``timeout_s`` bounds stalled input
    and should exceed the keyframe interval. ``reconnect_s`` delays retries.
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
    image_width: int = 1280
    image_height: int = 720

    def __post_init__(self) -> None:
        """Validate the network camera configuration."""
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
            or not isinstance(self.frame_rate, int)
            or self.frame_rate < 1
        ):
            raise ValueError(
                "'frame_rate' must be a whole number of frames a second, at "
                f"least 1, got {self.frame_rate!r}."
            )
        for name in ("image_width", "image_height"):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"'{name}' must be a positive integer.")

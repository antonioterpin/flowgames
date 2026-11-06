"""Episode recording policy, independent of PIV processing."""

from dataclasses import dataclass, field
from typing import Any

import goggles as gg

from flowgames.validation import is_number


@dataclass(frozen=True)
class RecordingConfig(gg.PrettyConfig):
    """Select image or video recording and its startup policy."""

    mode: str = "image"
    capture_at_s: float = 30.0
    first_frame_timeout_s: float = 60.0
    required: bool = False
    camera_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject unsupported modes and invalid capture deadlines."""
        if self.mode not in ("image", "video"):
            raise ValueError("Recording mode must be 'image' or 'video'.")
        if not is_number(self.capture_at_s) or self.capture_at_s < 0:
            raise ValueError("capture_at_s must be finite and nonnegative.")
        if (
            not is_number(self.first_frame_timeout_s)
            or self.first_frame_timeout_s <= 0
        ):
            raise ValueError(
                "first_frame_timeout_s must be finite and positive."
            )
        if not isinstance(self.required, bool):
            raise ValueError("required must be a boolean.")
        if not isinstance(self.camera_config, dict):
            raise ValueError("camera_config must be a mapping.")
        video_dir = self.camera_config.get("video_dir", "")
        if self.mode == "video" and not video_dir:
            raise ValueError(
                "Video recording requires camera_config.video_dir."
            )
        if self.mode == "image" and video_dir:
            raise ValueError("Image recording requires an empty video_dir.")

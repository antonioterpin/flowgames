"""Synthetic snapshots and local video for recording checks."""

import threading
import time

import numpy as np

from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.network.hw.recorder import NetworkRecorder

_VIDEO_FRAME_RATE = 10


class _SyntheticVideo(NetworkRecorder):
    """Encode a local test pattern through the production clip lifecycle."""

    def _input_args(self) -> list[str]:
        """Generate a test pattern independently of the snapshot cadence."""
        return [
            "-re",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={self.image_width}x{self.image_height}:rate={_VIDEO_FRAME_RATE}",
        ]

    def _recording_codec(self) -> list[str]:
        """Encode the synthetic source with one keyframe each second."""
        return [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(_VIDEO_FRAME_RATE),
            "-output_ts_offset",
            str(time.time()),
        ]


class SimulatedRecorder:
    """Provide paced NumPy snapshots or FFmpeg-generated episode videos."""

    def __init__(self, config: NetworkRecordingConfig) -> None:
        """Prepare a small deterministic pattern without a flow estimator."""
        self._closed = threading.Event()
        self._period = 1.0 / config.frame_rate
        y, x = np.indices((config.image_height, config.image_width))
        self._frame = ((x + y) % 256).astype(np.uint8)
        self._video = _SyntheticVideo(config) if config.video_dir else None

    def start(self) -> None:
        """Start synthetic video when requested."""
        if self._video is not None:
            self._video.start()

    def grab_image(self) -> np.ndarray:
        """Return a synthetic frame at the configured cadence."""
        if self._closed.wait(self._period):
            raise ConnectionError("The recorder is closed.")
        return self._frame.copy()

    def poll(self) -> bool:
        """Check synthetic video progress."""
        return self._video.poll() if self._video is not None else False

    def start_episode(self, episode: int) -> None:
        """Mark a synthetic video's episode start."""
        if self._video is not None:
            self._video.start_episode(episode)

    def stop_episode(self) -> None:
        """Complete the current synthetic clip."""
        if self._video is not None:
            self._video.stop_episode()

    def close(self) -> None:
        """Unblock snapshot acquisition and finish synthetic videos."""
        self._closed.set()
        if self._video is not None:
            self._video.close()

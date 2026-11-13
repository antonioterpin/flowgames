"""Per-episode PIV video, encoded from the camera's own frames.

The vision node's camera worker hands every grabbed pair to
:meth:`EpisodeVideo.add_pair`. During an episode the video keeps every
``decimation``-th camera frame in memory: the array the camera returned,
neither copied nor encoded, so the worker pays one list append per kept
frame and the flow pipeline it feeds is unaffected. When the episode stops,
a background thread pipes the buffer through FFmpeg into a downscaled H.264
``<episode>.mp4`` (episode numbers in four digits, as the network camera's
clips) and frees it. A run keeps one small video per episode instead of
~1 MB of raw pixels per frame.

Decimation counts camera frames: consecutive grabs alternate frame A and
frame B of a PIV pair, so decimation 2 keeps frame A of every pair (30 fps
at the 60 fps camera) and decimation 1 keeps both.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from typing import Any

import numpy as np

# Bounds one encode, so shutdown cannot hang on a stuck FFmpeg.
ENCODE_TIMEOUT_S = 600.0


def _gray8(frame: np.ndarray) -> np.ndarray:
    """One frame as the contiguous 8-bit gray bytes FFmpeg is told to expect.

    The Basler delivers uint8 already; the simulated camera's float frames
    (0-255) are clipped and converted, so each stays one video frame.
    """
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


class EpisodeVideo:
    """Buffer an episode's camera frames and encode them when it ends."""

    def __init__(
        self,
        *,
        video_dir: str,
        decimation: int,
        scale: float,
        camera_fps: float,
        logger: Any,
        ffmpeg: str = "ffmpeg",
        crf: int = 23,
        max_buffer_mb: float = 16384.0,
    ) -> None:
        """Check the settings and FFmpeg, and create the video folder.

        Args:
            video_dir: Folder the episode videos are written to.
            decimation: Keep every ``decimation``-th camera frame.
            scale: Downscale factor of the video, in (0, 1].
            camera_fps: Camera frame rate; the video plays at
                ``camera_fps / decimation``.
            logger: Goggles logger for progress and failures.
            ffmpeg: FFmpeg executable.
            crf: H.264 quality (lower is better and larger).
            max_buffer_mb: Memory cap of one episode's buffer; frames past
                it are dropped with a warning.

        Raises:
            ValueError: If a setting is out of range.
            RuntimeError: If FFmpeg is not installed.
        """
        if not isinstance(decimation, int) or decimation < 1:
            raise ValueError("video decimation must be a positive integer.")
        if not 0 < scale <= 1:
            raise ValueError("video scale must be in (0, 1].")
        if camera_fps <= 0:
            raise ValueError("The camera fps must be positive.")
        if shutil.which(ffmpeg) is None:
            raise RuntimeError(
                f"The PIV video needs FFmpeg, but {ffmpeg!r} is not installed."
            )
        os.makedirs(video_dir, exist_ok=True)
        self.video_dir = video_dir
        self.decimation = decimation
        self.scale = scale
        self.fps = camera_fps / decimation
        self.ffmpeg = ffmpeg
        self.crf = crf
        self._max_bytes = max_buffer_mb * 2**20
        self._logger = logger
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] | None = None
        self._episode = 0
        self._index = 0
        self._bytes = 0
        self._full = False
        self._encoders: list[threading.Thread] = []

    def start(self, episode: int) -> None:
        """Open the clip of ``episode``; an unclosed previous clip is saved.

        Args:
            episode: Episode number, used for the file name.
        """
        with self._lock:
            self._finish_locked()
            self._frames = []
            self._episode = episode
            self._index = 0
            self._bytes = 0
            self._full = False

    def add_pair(self, first: np.ndarray, second: np.ndarray) -> None:
        """Keep the pair's frames that the decimation selects.

        Called by the camera worker for every pair; outside an episode it
        does nothing.

        Args:
            first: The pair's first frame (frame A).
            second: The pair's second frame (frame B).
        """
        with self._lock:
            if self._frames is None:
                return
            for frame in (first, second):
                if self._index % self.decimation == 0 and not self._full:
                    if self._bytes + frame.nbytes > self._max_bytes:
                        self._full = True
                        self._logger.warning(
                            f"PIV video of episode {self._episode} reached "
                            f"its {self._max_bytes / 2**20:.0f} MB buffer; "
                            "later frames are not recorded."
                        )
                    else:
                        self._frames.append(frame)
                        self._bytes += frame.nbytes
                self._index += 1

    def buffered_frames(self) -> list[np.ndarray]:
        """The frames of the open clip so far (empty when none is open)."""
        with self._lock:
            return list(self._frames or [])

    def stop(self) -> None:
        """Close the open clip and encode it in the background."""
        with self._lock:
            self._finish_locked()

    def close(self) -> None:
        """Save any open clip and wait for every encode to finish."""
        self.stop()
        for encoder in self._encoders:
            encoder.join(timeout=ENCODE_TIMEOUT_S)
        self._encoders.clear()

    def _finish_locked(self) -> None:
        """Hand the open clip to an encoder thread; caller holds the lock."""
        frames, self._frames = self._frames, None
        if frames is None:
            return
        if not frames:
            self._logger.warning(
                f"PIV video of episode {self._episode} has no frames; "
                "nothing was saved."
            )
            return
        encoder = threading.Thread(
            target=self._encode,
            args=(frames, self._episode),
            name=f"piv-video-{self._episode:04d}",
        )
        encoder.start()
        self._encoders.append(encoder)

    def _encode(self, frames: list[np.ndarray], episode: int) -> None:
        """Pipe the frames through FFmpeg into ``<episode>.mp4``.

        The video appears at its final path only once FFmpeg succeeds; a
        failure is logged and leaves no file. The buffer is freed either way.

        Args:
            frames: The clip's frames, all of one shape.
            episode: Episode number, used for the file name.
        """
        path = os.path.join(self.video_dir, f"{episode:04d}.mp4")
        partial = os.path.join(self.video_dir, f".{episode:04d}.partial.mp4")
        height, width = frames[0].shape[:2]
        # Even output dimensions: H.264 with 4:2:0 chroma needs them.
        downscale = (
            f"scale=trunc(iw*{self.scale}/2)*2:trunc(ih*{self.scale}/2)*2"
        )
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{self.fps}",
            "-i",
            "-",
            "-vf",
            downscale,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            partial,
        ]
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stderr=subprocess.PIPE
            )
            assert process.stdin is not None, "FFmpeg reads frames on a pipe"
            assert process.stderr is not None, "FFmpeg reports on a pipe"
            for frame in frames:
                process.stdin.write(_gray8(frame).tobytes())
            process.stdin.close()
            message = process.stderr.read().decode(errors="replace").strip()
            if process.wait(timeout=ENCODE_TIMEOUT_S) != 0:
                raise RuntimeError(message or "FFmpeg failed")
            os.replace(partial, path)
            self._logger.info(
                f"Saved PIV video of episode {episode}: {path} "
                f"({len(frames)} frames)."
            )
        except Exception as error:
            if os.path.exists(partial):
                os.remove(partial)
            self._logger.error(
                f"PIV video of episode {episode} was not saved: {error}"
            )
        finally:
            frames.clear()

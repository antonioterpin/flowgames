"""Per-episode PIV video: buffering, decimation and the encoded MP4.

``EpisodeVideo`` keeps every ``decimation``-th camera frame of an episode
in memory and encodes them into ``<episode>.mp4`` when the episode stops.
The encoding tests run the real FFmpeg and read the video back with OpenCV.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from flowgames.vision.episode_video import EpisodeVideo

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="needs FFmpeg with libx264"
)


def _frame(value: int, shape: tuple[int, int] = (64, 96)) -> np.ndarray:
    """A uniform grayscale frame, so each frame is recognisable."""
    return np.full(shape, value, dtype=np.uint8)


def _video(tmp_path: Path, **overrides: object) -> EpisodeVideo:
    """An EpisodeVideo writing into tmp_path with test defaults."""
    settings: dict = {
        "video_dir": str(tmp_path / "videos"),
        "decimation": 2,
        "scale": 0.5,
        "camera_fps": 60.0,
        "logger": MagicMock(),
        **overrides,
    }
    return EpisodeVideo(**settings)


def _buffered(video: EpisodeVideo) -> list[int]:
    """The values of the frames buffered so far."""
    return [int(frame[0, 0]) for frame in video.buffered_frames()]


@pytest.mark.parametrize(
    ("decimation", "kept"),
    [(1, [0, 1, 2, 3, 4, 5, 6, 7]), (2, [0, 2, 4, 6]), (4, [0, 4])],
)
def test_decimation_counts_camera_frames(
    tmp_path: Path, decimation: int, kept: list[int]
) -> None:
    """Decimation 2 keeps frame A of each pair; 1 keeps A and B."""
    video = _video(tmp_path, decimation=decimation)
    video.start(0)
    for pair in range(4):
        video.add_pair(_frame(2 * pair), _frame(2 * pair + 1))
    assert (
        _buffered(video) == kept
    ), f"decimation {decimation} must keep frames {kept}"


def test_frames_outside_an_episode_are_ignored(tmp_path: Path) -> None:
    """Only frames between start_episode and stop_episode are kept."""
    video = _video(tmp_path)
    video.add_pair(_frame(1), _frame(2))
    assert video.buffered_frames() == [], "No clip is open before start."
    video.start(0)
    video.add_pair(_frame(3), _frame(4))
    assert _buffered(video) == [3], "An open clip keeps frames."


def test_the_buffer_stops_at_its_memory_cap(tmp_path: Path) -> None:
    """A clip longer than the cap keeps its start and warns once."""
    logger = MagicMock()
    # Each 64x96 frame is 6144 bytes; the cap holds two of them.
    video = _video(tmp_path, max_buffer_mb=2 * 6144 / 2**20, logger=logger)
    video.start(0)
    for pair in range(4):
        video.add_pair(_frame(pair), _frame(100 + pair))
    assert _buffered(video) == [0, 1], "Frames past the cap are dropped."
    assert logger.warning.call_count == 1, "The cap must warn exactly once."


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("decimation", 0, "decimation"),
        ("scale", 0.0, "scale"),
        ("scale", 1.5, "scale"),
        ("camera_fps", 0.0, "fps"),
        ("ffmpeg", "no-such-ffmpeg-binary", "FFmpeg"),
    ],
)
def test_invalid_settings_fail_at_startup(
    tmp_path: Path, setting: str, value: object, message: str
) -> None:
    """A video that could not be recorded refuses to start the node."""
    with pytest.raises((ValueError, RuntimeError), match=message):
        _video(tmp_path, **{setting: value})


@needs_ffmpeg
def test_stop_encodes_a_downscaled_mp4_and_frees_the_buffer(
    tmp_path: Path,
) -> None:
    """The episode's frames become <episode>.mp4 at the decimated rate."""
    video = _video(tmp_path)
    video.start(3)
    for pair in range(10):
        video.add_pair(_frame(20 * pair), _frame(255))
    video.stop()
    assert video.buffered_frames() == [], "Stop must free the buffer."
    video.close()

    path = tmp_path / "videos" / "0003.mp4"
    assert path.exists(), f"The clip must be saved as {path}"
    capture = cv2.VideoCapture(str(path))
    size = (
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    assert size == (48, 32), f"scale 0.5 must halve 96x64, got {size}"
    assert frames == 10, f"One frame per pair must be encoded, got {frames}"
    assert fps == pytest.approx(30.0), f"The clip must play at 30 fps: {fps}"
    assert not list(
        (tmp_path / "videos").glob(".*")
    ), "No partial file may remain after a successful encode."


@needs_ffmpeg
def test_close_finishes_an_episode_still_open(tmp_path: Path) -> None:
    """Shutting down mid-episode still saves what was captured."""
    video = _video(tmp_path)
    video.start(0)
    video.add_pair(_frame(10), _frame(20))
    video.close()
    assert (
        tmp_path / "videos" / "0000.mp4"
    ).exists(), "close() must encode the open clip."


def test_a_failed_encode_leaves_no_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An FFmpeg failure is logged, its partial file removed."""
    logger = MagicMock()
    video = _video(tmp_path, logger=logger)

    def failing_popen(*_: object, **__: object) -> MagicMock:
        process = MagicMock()
        process.stderr.read.return_value = b"encoder exploded"
        process.wait.return_value = 1
        return process

    monkeypatch.setattr(
        "flowgames.vision.episode_video.subprocess.Popen", failing_popen
    )
    video.start(0)
    video.add_pair(_frame(1), _frame(2))
    video.close()
    assert not list(
        (tmp_path / "videos").iterdir()
    ), "A failed encode must not leave a video or a partial file."
    assert "encoder exploded" in str(
        logger.error.call_args
    ), "The failure must be logged with FFmpeg's message."


def test_an_empty_episode_writes_nothing(tmp_path: Path) -> None:
    """An episode without frames warns instead of writing an empty clip."""
    logger = MagicMock()
    video = _video(tmp_path, logger=logger)
    video.start(0)
    video.close()
    assert not list((tmp_path / "videos").iterdir()), "No clip without frames."
    assert logger.warning.called, "An empty episode must be reported."


@needs_ffmpeg
def test_float_frames_encode_one_video_frame_each(tmp_path: Path) -> None:
    """The simulated camera's float frames are saved as 8-bit video."""
    video = _video(tmp_path)
    video.start(0)
    for pair in range(5):
        frame = np.full((64, 96), 40.0 * pair, dtype=np.float32)
        video.add_pair(frame, frame)
    video.close()
    capture = cv2.VideoCapture(str(tmp_path / "videos" / "0000.mp4"))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    assert frames == 5, f"Each float frame must be one video frame: {frames}"

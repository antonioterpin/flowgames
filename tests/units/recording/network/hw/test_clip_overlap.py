"""Real packet timestamps determine whether an episode has usable footage."""

import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.network.hw.recorder import NetworkRecorder, _Episode

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="needs ffmpeg and ffprobe",
)


@pytest.fixture(params=[False, True], ids=["finalized", "live"])
def source(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """Six seconds of video with wall-clock timestamps and optional indexing."""
    recording = tmp_path / "recording_000.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=10",
            "-t",
            "6",
            "-c:v",
            "mpeg4",
            "-g",
            "10",
            "-output_ts_offset",
            "1700000000",
            "-live",
            str(int(request.param)),
            str(recording),
        ],
        check=True,
        timeout=10,
    )
    return recording


@pytest.mark.parametrize("start", [6.0, 10.0])
def test_nonoverlapping_footage_is_retained(
    source: Path, tmp_path: Path, start: float
) -> None:
    """A stale source is recoverable even when FFmpeg can export old frames."""
    recorder = NetworkRecorder(
        NetworkRecordingConfig(url="stream", video_dir=str(tmp_path))
    )
    recorder.recordings.append(source)
    logger = Mock()
    recorder._summary_logger = logger
    original = source.read_bytes()

    recorder._cut(_Episode(7, 1700000000 + start, 0), 1700000012.0, 0)
    recorder.close()

    assert not (tmp_path / "0007.mp4").exists(), "Never publish stale footage"
    assert not list(tmp_path.glob("*.partial.mp4")), "Remove partial exports"
    assert source.read_bytes() == original, "Retain the source for recovery"
    assert any(
        "does not overlap" in call.args[0]
        for call in logger.warning.call_args_list
    ), "Explain why the episode has no usable footage"


@pytest.mark.parametrize("start", [5.5, 5.95])
def test_partial_overlap_still_exports(
    source: Path, tmp_path: Path, start: float
) -> None:
    """Footage within the final frame's duration can form a short clip."""
    recorder = NetworkRecorder(
        NetworkRecordingConfig(url="stream", video_dir=str(tmp_path))
    )
    recorder.recordings.append(source)

    recorder._cut(_Episode(7, 1700000000 + start, 0), 1700000008.0, 0)
    recorder.close()

    clip = tmp_path / "0007.mp4"
    assert clip.exists(), "Publish overlapping footage even when it ends early"
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(clip), "-f", "null", "-"],
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, "The exported clip must decode successfully"
    assert not source.exists(), "Successful extraction allows source cleanup"

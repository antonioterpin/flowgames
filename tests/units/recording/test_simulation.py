"""Synthetic recording exercises snapshots and the real video clip lifecycle."""

import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.simulation import SimulatedRecorder


def test_synthetic_images_need_no_external_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Snapshots are independent NumPy frames, even without FFmpeg installed."""
    monkeypatch.setattr(shutil, "which", lambda _: None)
    recorder = SimulatedRecorder(
        NetworkRecordingConfig(
            url="synthetic", image_width=32, image_height=24, frame_rate=100
        )
    )
    recorder.start()
    first = recorder.grab_image()
    first[:] = 0
    second = recorder.grab_image()
    recorder.close()
    assert second.shape == (24, 32), "Keep the selected dimensions"
    assert second.dtype == np.uint8, "Keep the selected snapshot format"
    assert second.std() > 0, "Callers cannot modify future snapshots"
    with pytest.raises(ConnectionError, match="closed"):
        recorder.grab_image()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_synthetic_video_creates_an_episode_clip(tmp_path: Path) -> None:
    """Simulation produces an actual MP4 through the production clip path."""
    recorder = SimulatedRecorder(
        NetworkRecordingConfig(
            url="synthetic",
            image_width=1280,
            image_height=720,
            frame_rate=1,
            video_dir=str(tmp_path),
            clip_flush_s=0,
        )
    )
    try:
        recorder.start()
        deadline = time.monotonic() + 10
        while not recorder.poll():
            assert time.monotonic() < deadline, "Synthetic recording must start"
            time.sleep(0.02)
        recorder.start_episode(3)
        end = time.monotonic() + 1.2
        while time.monotonic() < end:
            recorder.poll()
            time.sleep(0.02)
        recorder.stop_episode()
    finally:
        recorder.close()
    assert (
        tmp_path / "0003.mp4"
    ).stat().st_size > 0, "Keep a playable episode artifact"
    assert not list(
        tmp_path.glob("recording_*.mkv")
    ), "Clean successful temporary recordings"

"""Recording policy and backend settings stay independent of PIV."""

import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from flowgames.recording.config import RecordingConfig
from flowgames.recording.network.config import NetworkRecordingConfig


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "photo"}, "mode"),
        ({"capture_at_s": -1}, "capture_at_s"),
        ({"capture_at_s": True}, "capture_at_s"),
        ({"capture_at_s": float("nan")}, "capture_at_s"),
        ({"first_frame_timeout_s": 0}, "first_frame_timeout_s"),
        ({"required": 1}, "required"),
        ({"mode": "video"}, "video_dir"),
        ({"camera_config": {"video_dir": "/tmp/clips"}}, "video_dir"),
    ],
)
def test_invalid_capture_policies_are_rejected(kwargs, match) -> None:
    """Reject ambiguous or unusable capture policies before startup."""
    with pytest.raises(ValueError, match=match):
        RecordingConfig(**kwargs)


def test_recording_config_has_no_piv_settings() -> None:
    """Recording settings exclude trigger, calibration, and flow fields."""
    names = {item.name for item in fields(NetworkRecordingConfig)}
    assert names.isdisjoint(
        {"homography", "triggered_mode", "offset_x", "offset_y", "sim_config"}
    ), "Keep PIV concerns outside recording"


def test_recording_imports_do_not_load_piv() -> None:
    """Import and construct recording policy with all vision imports blocked."""
    code = """
import importlib.abc
import sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("flowgames.vision"):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from flowgames.recording.launcher import launch_recording
from flowgames.recording.simulation import SimulatedRecorder
from flowgames.recording.network.config import NetworkRecordingConfig
config = NetworkRecordingConfig(url="synthetic", image_width=8, image_height=8)
recorder = SimulatedRecorder(config)
recorder.close()
"""
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (
        result.returncode == 0
    ), f"Recording must be usable independently: {result.stderr}"

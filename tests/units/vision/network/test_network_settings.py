"""Independent decoder and clip settings for each network camera."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from flowgames.vision.camera import NetworkCameraConfig
from flowgames.vision.network.hw.camera import NetworkCamera


def test_decoder_and_clip_settings_belong_to_each_camera(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Custom tools and buffering affect only the camera that selects them."""
    monkeypatch.setattr("shutil.which", lambda program: program)
    defaults = dict(
        camera_model="network",
        url="srt://camera:8500",
        image_width=32,
        image_height=24,
    )
    first = NetworkCamera(
        NetworkCameraConfig.from_config(
            {
                **defaults,
                "ffmpeg": "/tools/ffmpeg",
                "ffprobe": "/tools/ffprobe",
                "probe_size_bytes": 250_000,
                "analyze_duration_s": 0.25,
                "stop_timeout_s": 0.75,
                "clip_flush_s": 0.5,
                "clip_timeout_s": 7.0,
            }
        )
    )
    second = NetworkCamera(NetworkCameraConfig.from_config(defaults))
    command = first._command()
    assert command[0] == "/tools/ffmpeg", "Use the selected decoder"
    assert (
        command[command.index("-probesize") + 1] == "250000"
    ), "Use byte limit"
    assert command[command.index("-analyzeduration") + 1] == "250000", "Use us"
    assert first.stop_timeout_s == 0.75, "Use the selected shutdown bound"
    assert first.clip_flush_s == 0.5, "Use the selected recording flush delay"
    assert second._command()[0] == "ffmpeg", "Another camera retains defaults"
    assert second.probe_size_bytes == 500_000, "Buffering is per instance"
    result = Mock(returncode=0, stdout="100.0", stderr="")
    run = Mock(return_value=result)
    monkeypatch.setattr(
        "flowgames.vision.network.hw.camera.subprocess.run", run
    )
    first._cut_clip(
        tmp_path / "recording.mkv", 101.0, 102.0, tmp_path / "clip.mp4"
    )
    probe, cut = run.call_args_list
    assert probe.args[0][0] == "/tools/ffprobe", "Use this camera's probe"
    assert cut.args[0][0] == "/tools/ffmpeg", "Use this camera's clip tool"
    assert (
        probe.kwargs["timeout"] == cut.kwargs["timeout"] == 7.0
    ), "Bound both tools"


@pytest.mark.parametrize("start_time", ["N/A", "nan", "inf", "-inf"])
def test_clipping_rejects_unavailable_start_times(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, start_time: str
) -> None:
    """Unusable probe metadata follows the recoverable clip-failure path."""
    monkeypatch.setattr("shutil.which", lambda program: program)
    camera = NetworkCamera(
        NetworkCameraConfig.from_config(
            {
                "camera_model": "network",
                "url": "srt://camera:8500",
                "image_width": 32,
                "image_height": 24,
            }
        )
    )
    run = Mock(return_value=Mock(returncode=0, stdout=start_time, stderr=""))
    monkeypatch.setattr(
        "flowgames.vision.network.hw.camera.subprocess.run", run
    )
    with pytest.raises(RuntimeError, match="no valid start time"):
        camera._cut_clip(
            tmp_path / "recording.mkv", 1.0, 2.0, tmp_path / "clip.mp4"
        )
    assert (
        run.call_count == 1
    ), "Do not invoke clipping with invalid time bounds"

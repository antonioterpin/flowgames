"""Independent decoder and clip settings for each network camera."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.network.hw.recorder import NetworkRecorder


def test_decoder_and_clip_settings_belong_to_each_camera(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Custom tools and buffering affect only the camera that selects them."""
    monkeypatch.setattr("shutil.which", lambda program: program)
    defaults = dict(
        url="srt://camera:8500",
        image_width=32,
        image_height=24,
    )
    first = NetworkRecorder(
        NetworkRecordingConfig.from_config(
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
    second = NetworkRecorder(NetworkRecordingConfig.from_config(defaults))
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
    result = Mock(
        returncode=0,
        stdout=json.dumps(
            {
                "format": {"start_time": "100.0"},
                "packets": [{"pts_time": "101.0"}],
            }
        ),
        stderr="",
    )

    def run_tool(command, **kwargs):
        if command[0] == "/tools/ffmpeg":
            Path(command[-1]).write_bytes(b"clip")
        return result

    run = Mock(side_effect=run_tool)
    monkeypatch.setattr(
        "flowgames.recording.network.hw.recorder.subprocess.run", run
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
    camera = NetworkRecorder(
        NetworkRecordingConfig.from_config(
            {
                "url": "srt://camera:8500",
                "image_width": 32,
                "image_height": 24,
            }
        )
    )
    run = Mock(
        return_value=Mock(
            returncode=0,
            stdout=json.dumps({"format": {"start_time": start_time}}),
            stderr="",
        )
    )
    monkeypatch.setattr(
        "flowgames.recording.network.hw.recorder.subprocess.run", run
    )
    with pytest.raises(RuntimeError, match="no valid start time"):
        camera._cut_clip(
            tmp_path / "recording.mkv", 1.0, 2.0, tmp_path / "clip.mp4"
        )
    assert (
        run.call_count == 1
    ), "Do not invoke clipping with invalid time bounds"


@pytest.mark.parametrize(
    "packets",
    [
        [],
        [{}],
        [{"pts_time": "N/A"}],
        [{"pts_time": "nan"}],
        [{"pts_time": "101.0", "duration_time": "inf"}],
        [{"pts_time": "100.9", "duration_time": "0.1"}],
        [{"pts_time": "102.0"}],
    ],
)
def test_clipping_requires_usable_packet_timestamps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, packets: list[dict]
) -> None:
    """Only known packet timestamps within the episode prove overlap."""
    monkeypatch.setattr("shutil.which", lambda program: program)
    recorder = NetworkRecorder(NetworkRecordingConfig(url="stream"))
    run = Mock(
        return_value=Mock(
            returncode=0,
            stdout=json.dumps(
                {"format": {"start_time": "100.0"}, "packets": packets}
            ),
            stderr="",
        )
    )
    monkeypatch.setattr(
        "flowgames.recording.network.hw.recorder.subprocess.run", run
    )

    with pytest.raises(RuntimeError, match="does not overlap the episode"):
        recorder._cut_clip(
            tmp_path / "recording.mkv", 101.0, 102.0, tmp_path / "clip.mp4"
        )

    assert run.call_count == 1, "Reject unavailable footage before extraction"

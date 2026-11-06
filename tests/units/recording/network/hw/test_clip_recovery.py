"""Failed exports retain source footage and never publish partial clips."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.network.hw.recorder import NetworkRecorder, _Episode


@pytest.mark.parametrize("outcome", ["success", "error", "timeout", "empty"])
def test_export_cleanup_preserves_recoverable_footage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
) -> None:
    """Only a complete export permits the temporary source to be deleted."""
    monkeypatch.setattr("shutil.which", lambda program: program)
    recorder = NetworkRecorder(
        NetworkRecordingConfig(url="stream", video_dir=str(tmp_path))
    )
    source = tmp_path / "recording_000.mkv"
    source.write_bytes(b"original footage")
    recorder.recordings.append(source)
    clip = tmp_path / "0007.mp4"

    def run_tool(command, **kwargs):
        if command[0] == "ffprobe":
            return Mock(
                returncode=0,
                stdout=json.dumps(
                    {
                        "format": {"start_time": "100.0"},
                        "packets": [{"pts_time": "101.0"}],
                    }
                ),
                stderr="",
            )
        output = Path(command[-1])
        assert output != clip, "Write exports to a temporary path"
        assert not clip.exists(), "Publish only completed clips"
        output.write_bytes(b"clip" if outcome != "empty" else b"")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(command, 1)
        return Mock(
            returncode=int(outcome == "error"),
            stdout="",
            stderr="cannot export",
        )

    monkeypatch.setattr(
        "flowgames.recording.network.hw.recorder.subprocess.run", run_tool
    )
    recorder._cut(_Episode(7, 101.0, 0), 103.0, 0)
    recorder.close()
    assert not list(
        tmp_path.glob("*.partial.mp4")
    ), "Discard incomplete export output"
    if outcome == "success":
        assert clip.read_bytes() == b"clip", "Expose the completed artifact"
        assert not source.exists(), "Remove sources after successful extraction"
    else:
        assert (
            not clip.exists()
        ), "Failed exports must not resemble completed clips"
        assert (
            source.read_bytes() == b"original footage"
        ), "Keep footage for recovery"

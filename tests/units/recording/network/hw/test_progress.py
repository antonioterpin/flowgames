"""Video readiness follows muxed timestamps and partial progress reads."""

import io
import os
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.network.hw.recorder import NetworkRecorder, _Connection


@pytest.fixture
def recording(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[tuple[NetworkRecorder, int]]:
    """Feed FFmpeg progress through a real pipe without a video encoder."""
    monkeypatch.setattr("shutil.which", lambda program: program)
    recorder = NetworkRecorder(
        NetworkRecordingConfig(
            url="stream", video_dir=str(tmp_path), timeout_s=1, reconnect_s=0
        )
    )
    reader, writer = os.pipe()
    process = Mock(stdout=os.fdopen(reader, "rb", buffering=0))
    process.poll.return_value = None
    recorder._connection = _Connection(process, io.BytesIO())
    try:
        yield recorder, writer
    finally:
        os.close(writer)
        recorder.close()


def test_packet_progress_needs_no_frame_counter(recording) -> None:
    """Stream-copy progress can omit frame counts and split a timestamp line."""
    recorder, writer = recording
    assert not recorder.poll(), "Opening a stream is not evidence of input"
    os.write(writer, b"out_time_us=N/A\nprogress=continue\nout_time_")
    assert not recorder.poll(), "Wait for a complete usable timestamp"
    os.write(writer, b"us=0\nprogress=continue\n")
    assert recorder.poll(), "The first muxed timestamp makes video ready"
    os.write(writer, b"out_time_us=500000\nprogress=continue\n")
    assert recorder.poll(), "Later timestamps keep the stream healthy"


def test_repeated_progress_times_out_and_reconnects(
    recording, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Progress messages without new video eventually disconnect the source."""
    recorder, writer = recording
    os.write(writer, b"out_time_us=0\n")
    assert recorder.poll(), "Begin with actual video progress"
    connection = recorder._connection
    connection.progress_at = time.monotonic() - 2
    os.write(writer, b"out_time_us=0\nprogress=continue\n")
    with pytest.raises(ConnectionError, match="No recorded frames"):
        recorder.poll()
    assert recorder._connection is None, "Close the stalled connection"
    connect = Mock(side_effect=OSError("retry attempted"))
    monkeypatch.setattr(recorder, "_connect", connect)
    with pytest.raises(OSError, match="retry attempted"):
        recorder.poll()
    connect.assert_called_once()


def test_closed_recorder_rejects_progress(recording) -> None:
    """Closing video capture permanently prevents reconnects."""
    recorder, _ = recording
    recorder.close()
    with pytest.raises(ConnectionError, match="closed"):
        recorder.poll()


@pytest.mark.parametrize("failure", ["exit", "pipe", "malformed"])
def test_bad_progress_disconnects_cleanly(recording, failure: str) -> None:
    """Broken progress sources become recoverable input errors."""
    recorder, writer = recording
    connection = recorder._connection
    if failure == "exit":
        connection.process.poll.return_value = 1
        connection.process.wait.return_value = 1
        connection.errors.write(b"stream disappeared")
        message = "stream disappeared"
    elif failure == "pipe":
        connection.process.stdout.close()
        message = "closed"
    else:
        os.write(writer, b"out_time_us=invalid\n")
        message = "invalid"
    with pytest.raises(ConnectionError, match=message):
        recorder.poll()
    assert recorder._connection is None, "Release broken progress sources"

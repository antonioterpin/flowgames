"""Check network-camera decoding, reconnection, and episode recording.

Most tests use a fake FFmpeg process. Local-clip decoding and cutting tests
use real FFmpeg when installed.
"""

from __future__ import annotations

import math
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

import flowgames.recording.network.hw.recorder as network_module
from flowgames import settings as camera_module
from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.network.hw.recorder import NetworkRecorder
from flowgames.recording.recorder import get_recorder

_WIDTH, _HEIGHT = 32, 24
_SIZE = {"image_width": _WIDTH, "image_height": _HEIGHT}
_STREAM = "srt://10.0.0.2:8500?latency=200000"

# The stand-in for ffmpeg: notes when it starts, writes one frame of each
# value ("-" pauses 0.4 s instead), then hangs (a stalled stream), hangs
# deaf to being asked to stop, stops half way through a frame, or fails
# with a message.
_STAND_IN = """
import signal, sys, time
log, width, height, values, ending, message = sys.argv[1:7]
if ending == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(log, "a") as f:
    f.write(f"{time.monotonic()}\\n")
size = int(width) * int(height)
out = sys.stdout.buffer
for value in filter(None, values.split(",")):
    if value == "-":
        time.sleep(0.4)
        continue
    out.write(bytes([int(value)]) * size)
    out.flush()
if ending == "half":
    out.write(bytes(size // 2))
    out.flush()
elif ending == "fail":
    sys.stderr.write(message)
    sys.exit(1)
else:
    time.sleep(30)
"""


def _config(**overrides: Any) -> NetworkRecordingConfig:
    """A network camera's config: 32 x 24 frames from the setup's stream.

    Nothing skipped unless asked: the stand-in's frames come at once.
    """
    return NetworkRecordingConfig.from_config(
        {
            "url": _STREAM,
            "image_width": _WIDTH,
            "image_height": _HEIGHT,
            "skip_s": 0.0,
            "clip_flush_s": 0.0,
            **overrides,
        }
    )


@pytest.fixture
def cameras() -> Iterator[list[NetworkRecorder]]:
    """Cameras a test builds, closed at its end (no stand-in outlives it)."""
    built: list[NetworkRecorder] = []
    yield built
    for camera in built:
        camera.close()


@pytest.fixture
def stream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cameras: list[NetworkRecorder],
) -> Callable[..., tuple[NetworkRecorder, Path]]:
    """Builds a camera whose ffmpeg is the stand-in.

    Returns:
        A function of the stand-in's frame values, its ending ("hang",
        "stubborn", "half" or "fail"), its message and config overrides,
        giving the camera and the file each connection's start time is
        noted in.
    """

    def build(
        values: tuple[int | str, ...] = (),
        ending: str = "hang",
        message: str = "",
        **overrides: Any,
    ) -> tuple[NetworkRecorder, Path]:
        starts = tmp_path / "starts.txt"
        command = [
            sys.executable,
            "-c",
            _STAND_IN,
            str(starts),
            str(_WIDTH),
            str(_HEIGHT),
            ",".join(map(str, values)),
            ending,
            message,
        ]
        monkeypatch.setattr(
            NetworkRecorder, "_command", lambda self, recording=None: command
        )
        camera = NetworkRecorder(_config(**overrides))
        cameras.append(camera)
        return camera, starts

    return build


@pytest.fixture
def cuts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """The clips cut, as (recording, start, end, clip); no waiting first.

    The stub writes each clip, as the real cut would.
    """
    made: list[tuple[Any, ...]] = []

    def cut(
        self: NetworkRecorder,
        recording: Path,
        start: float,
        end: float,
        clip: Path,
    ) -> None:
        made.append((recording, start, end, clip))
        clip.write_bytes(b"clip")

    monkeypatch.setattr(NetworkRecorder, "_cut_clip", cut)
    return made


def _starts(path: Path) -> list[float]:
    """The connections' start times, in order (none yet: an empty list)."""
    return [float(t) for t in path.read_text().split()] if path.exists() else []


def test_the_command_decodes_the_stream_to_grey_frames_at_the_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The command reads the URL on the wall clock, paces and greys."""
    monkeypatch.setattr(network_module.shutil, "which", lambda name: name)

    command = NetworkRecorder(_config(frame_rate=5))._command()

    assert command[0] == "ffmpeg", command
    assert command[command.index("-i") + 1] == _STREAM, command
    reading = command[: command.index("-i")]
    assert (
        reading[reading.index("-probesize") + 1] == "500000"
    ), f"Read 0.5 MB ahead at most, so the first frames are live: {reading}"
    assert (
        reading[reading.index("-analyzeduration") + 1] == "500000"
    ), f"Read 0.5 s ahead at most, so the first frames are live: {reading}"
    assert (
        reading[reading.index("-use_wallclock_as_timestamps") + 1] == "1"
    ), f"Timestamps on the wall clock, to cut episodes by: {reading}"
    assert "-copyts" in command, f"Kept as they come, not from 0: {command}"
    assert (
        command[command.index("-vf") + 1] == "fps=5,scale=32:24"
    ), "Paced to the frame rate, at the configured size"
    assert command[command.index("-pix_fmt") + 1] == "gray", "Mono8"
    assert command[-3:] == ["-f", "rawvideo", "pipe:1"], command
    assert "matroska" not in command, f"No recording unless asked: {command}"


def test_the_command_records_the_stream_untouched_when_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A second output copies the stream into the recording, as sent."""
    monkeypatch.setattr(network_module.shutil, "which", lambda name: name)
    recording = tmp_path / "recording_000.mkv"

    command = NetworkRecorder(_config(video_dir=str(tmp_path)))._command(
        recording
    )

    start = command.index("matroska") - 5
    assert command[start : start + 9] == [
        "-map",
        "0:v",
        "-c",
        "copy",
        "-f",
        "matroska",
        "-cluster_time_limit",
        "1000",
        str(recording),
    ], f"The stream copied into the recording, flushed each second: {command}"
    assert "rawvideo" not in command, "Do not decode video previews"
    assert "-vf" not in command, "Do not filter encoded video packets"
    assert (
        command[command.index("-progress") + 1] == "pipe:1"
    ), "Monitor packet progress"


def test_the_first_second_is_dropped_by_default() -> None:
    """The camera's backlog from before a connection is not served."""
    config = NetworkRecordingConfig.from_config({"url": _STREAM, **_SIZE})

    assert config.skip_s == 1.0, f"Got {config.skip_s} s"


def test_the_first_skip_s_of_a_connection_is_dropped(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """Frames within skip_s of a connection's first are not served."""
    camera, _ = stream(values=(1, 2, "-", 3), skip_s=0.3)

    frame = camera.grab_image()

    assert np.all(frame == 3), f"The first frame after 0.3 s: {frame[0, 0]}"


def test_a_frame_is_waited_for_10_s_by_default() -> None:
    """Above the slowest connect seen (5.4 s), the keyframe a second in."""
    assert _config().timeout_s == 10.0, f"Got {_config().timeout_s} s"


def test_frames_come_back_one_per_grab_grey_at_the_size(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """Each grab reads the next frame the stream decodes."""
    camera, _ = stream(values=(10, 20, 30))

    frames = [camera.grab_image() for _ in range(3)]

    for frame, value in zip(frames, (10, 20, 30), strict=True):
        assert frame.shape == (_HEIGHT, _WIDTH), f"32 x 24: {frame.shape}"
        assert frame.dtype == np.uint8, f"Mono8: {frame.dtype}"
        assert np.all(frame == value), f"Frame of {value}: {np.unique(frame)}"
    assert (camera.image_width, camera.image_height) == (
        _WIDTH,
        _HEIGHT,
    ), f"The camera's size: {camera.image_width} x {camera.image_height}"


def test_one_connection_serves_every_grab(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """The camera allows one viewer: the run keeps one connection."""
    camera, starts = stream(values=(1, 2, 3, 4))

    camera.start()
    for _ in range(4):
        camera.grab_image()

    assert len(_starts(starts)) == 1, "One connection for every grab"


def test_nothing_connects_before_start_or_a_grab(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """Building the camera does not take the stream's one connection."""
    _, starts = stream(values=(1,))

    assert _starts(starts) == [], "Built, not connected"


def test_a_stream_that_fails_raises_saying_why(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """The worker warns with ffmpeg's own message as the reason."""
    camera, _ = stream(
        ending="fail", message="Connection failed: Input/output error"
    )

    with pytest.raises(ConnectionError, match="Input/output error"):
        camera.grab_image()


def test_a_stream_that_stops_mid_frame_raises(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """Half a frame is no frame."""
    camera, _ = stream(values=(7,), ending="half")

    camera.grab_image()
    with pytest.raises(ConnectionError, match="no frame from"):
        camera.grab_image()


def test_a_stalled_stream_raises_after_the_timeout(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """The grab gives up at timeout_s, not when the stream comes back."""
    camera, _ = stream(timeout_s=0.3)

    start = time.monotonic()
    with pytest.raises(ConnectionError, match=r"0\.3 s"):
        camera.grab_image()

    assert time.monotonic() - start < 5.0, "It must not wait the stream out"


def test_the_next_grab_reconnects_once_the_wait_is_over(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """After a failure, a new connection, reconnect_s after the last closed."""
    camera, starts = stream(ending="fail", message="gone", reconnect_s=0.5)

    with pytest.raises(ConnectionError):
        camera.grab_image()
    failed = time.monotonic()
    with pytest.raises(ConnectionError):
        camera.grab_image()

    first, second = _starts(starts)
    assert second - failed >= 0.5 - 0.05, (
        "The camera needs reconnect_s between connections, got "
        f"{second - failed:.3f} s"
    )
    assert second > first, "A second connection"


def test_close_ends_the_connection_for_good(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """Closed: the stand-in is gone and a grab does not reconnect."""
    camera, starts = stream(values=(5,))
    camera.grab_image()

    camera.close()

    with pytest.raises(ConnectionError, match="closed"):
        camera.grab_image()
    assert len(_starts(starts)) == 1, "No connection after close"


def test_starting_again_keeps_the_one_connection(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """A second start() while connected does not connect again."""
    camera, starts = stream(values=(1,))

    camera.start()
    camera.start()
    camera.grab_image()

    assert len(_starts(starts)) == 1, "Still one connection"


def test_closing_while_a_grab_waits_ends_that_grab(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """The node's shutdown: a grab waiting on the stream raises, closed."""
    camera, starts = stream(timeout_s=10.0)
    camera.start()
    raised: list[BaseException] = []

    def grab() -> None:
        try:
            camera.grab_image()
        except ConnectionError as e:
            raised.append(e)

    worker = threading.Thread(target=grab)
    worker.start()
    time.sleep(0.3)
    camera.close()
    worker.join(timeout=5.0)

    assert not worker.is_alive(), "The grab must end when the camera closes"
    assert len(raised) == 1, f"The waiting grab raises: {raised}"
    assert len(_starts(starts)) == 1, "No connection after close"


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(OSError(9, "Bad file descriptor"), id="pipe"),
        pytest.param(ValueError("I/O operation on closed file"), id="file"),
    ],
)
def test_a_read_cut_off_by_close_raises_closed(
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    error: Exception,
) -> None:
    """A read whose pipes close() shut under it says the camera is closed.

    The race the shutdown runs: the node's worker expects a
    ConnectionError, not the closed file's own error.
    """
    camera, _ = stream(values=(1,))

    def cut_off(self: NetworkRecorder, connection: object) -> bytes:
        self.close()
        raise error

    monkeypatch.setattr(NetworkRecorder, "_read_frame", cut_off)

    with pytest.raises(ConnectionError, match="closed"):
        camera.grab_image()


def test_an_ffmpeg_deaf_to_stop_is_killed(
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[..., tuple[NetworkRecorder, Path]],
) -> None:
    """Closing never hangs on an ffmpeg that ignores being asked to stop."""
    camera, _ = stream(values=(1,), ending="stubborn", stop_timeout_s=0.2)
    camera.grab_image()  # the stand-in is deaf to stop by its first frame
    connection = camera._connection
    assert connection is not None, "Started, so connected"

    start = time.monotonic()
    camera.close()

    assert (
        time.monotonic() - start < 5.0
    ), "Killed after the configured stop timeout"
    assert (
        connection.process.poll() is not None
    ), "The stand-in must be gone after close"


def test_a_missing_ffmpeg_is_refused_when_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not a camera that is down: the run cannot read any stream."""
    monkeypatch.setattr(network_module.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="ffmpeg"):
        NetworkRecorder(_config())


@pytest.fixture
def live_stream(tmp_path: Path) -> Iterator[str]:
    """A stand-in camera: a test pattern streamed live on a local UDP port.

    A second ffmpeg sends a 64 x 48 clip at 10 frames a second, a
    keyframe a second, in real time and in a loop, as the setup's camera
    streams; the URL is given to read it at.
    """
    clip = tmp_path / "pattern.ts"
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
            "4",
            "-g",
            "10",
            str(clip),
        ],
        check=True,
    )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"udp://127.0.0.1:{port}"
    sender = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-re",
            "-stream_loop",
            "-1",
            "-i",
            str(clip),
            "-c",
            "copy",
            "-f",
            "mpegts",
            f"{url}?pkt_size=1316",
        ]
    )
    yield url
    sender.terminate()
    sender.wait(timeout=5)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_real_ffmpeg_decodes_a_live_stream(
    live_stream: str, cameras: list[NetworkRecorder]
) -> None:
    """The command as built: grey 32 x 24 frames from a live stream."""
    camera = NetworkRecorder(_config(url=live_stream, frame_rate=5))
    cameras.append(camera)

    frames = [camera.grab_image() for _ in range(3)]

    shapes = [f.shape for f in frames]
    assert all(s == (_HEIGHT, _WIDTH) for s in shapes), f"32 x 24: {shapes}"
    assert all(
        f.dtype == np.uint8 for f in frames
    ), f"Mono8: {[f.dtype for f in frames]}"
    assert frames[0].std() > 0, "The test pattern, not a blank frame"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_real_ffmpeg_records_and_cuts_an_episode(
    monkeypatch: pytest.MonkeyPatch, live_stream: str, tmp_path: Path
) -> None:
    """Live stream to clip: a 2 s episode kept as 0007.mp4, no recording.

    The clip may begin up to a keyframe (1 s) before the episode.
    """
    videos = tmp_path / "videos" / "netcam"
    camera = NetworkRecorder(
        _config(
            url=live_stream,
            frame_rate=5,
            video_dir=str(videos),
            clip_flush_s=1.0,
        )
    )
    camera.start()
    deadline = time.monotonic() + 10
    while not camera.poll():
        assert time.monotonic() < deadline, "The stream must start recording"
        time.sleep(0.02)
    camera.start_episode(7)
    time.sleep(2.0)
    camera.stop_episode()

    camera.close()

    clip = videos / "0007.mp4"
    assert clip.exists(), f"The episode's clip, got {list(videos.iterdir())}"
    seconds = _duration(clip)
    assert 1.5 <= seconds <= 3.5, f"About the episode's 2 s, got {seconds} s"
    assert sorted(p.name for p in videos.iterdir()) == [
        "0007.mp4"
    ], "Only the clip stays: the recording is deleted"


def _duration(media: Path) -> float:
    """A media file's duration, from ffprobe, s."""
    return float(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(media),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )


def test_an_episode_before_any_connection_has_no_video(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
) -> None:
    """Nothing recorded yet: no clip, and a warning saying so."""
    camera, _ = stream(values=(1,), video_dir=str(tmp_path))
    logger = MagicMock()
    camera._summary_logger = logger
    camera.start_episode(2)
    camera.stop_episode()
    camera.close()

    warnings = " ".join(str(c[0][0]) for c in logger.warning.call_args_list)
    assert (
        "No video for episode 2: the stream was not recorded" in warnings
    ), f"Warned, got {warnings!r}"
    assert cuts == [], f"Nothing to cut from, got {cuts}"


def test_each_connection_records_to_a_file_of_its_own(
    stream: Callable[..., tuple[NetworkRecorder, Path]], tmp_path: Path
) -> None:
    """A reconnect starts a new recording: the last one is never overwritten."""
    camera, _ = stream(
        ending="fail", message="gone", reconnect_s=0.0, video_dir=str(tmp_path)
    )

    for _ in range(2):
        with pytest.raises(ConnectionError):
            camera.grab_image()

    assert camera.recordings == [
        tmp_path / "recording_000.mkv",
        tmp_path / "recording_001.mkv",
    ], f"One recording per connection, got {camera.recordings}"


def test_an_episode_is_cut_from_the_recording_when_it_stops(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
) -> None:
    """Its wall-clock span, out of the recording, as <video_dir>/0007.mp4."""
    camera, _ = stream(values=(1,), video_dir=str(tmp_path))
    camera.start()
    before = time.time()
    camera.start_episode(7)
    time.sleep(0.2)
    camera.stop_episode()
    camera.close()

    assert len(cuts) == 1, f"One clip for the one episode, got {cuts}"
    recording, start, end, clip = cuts[0]
    assert recording == tmp_path / "recording_000.mkv", recording
    assert clip == tmp_path / "0007.mp4", f"Named by its episode: {clip}"
    assert before <= start < end <= time.time(), (start, end)
    assert end - start == pytest.approx(
        0.2, abs=0.1
    ), f"The episode's span on the wall clock: {end - start:.3f} s"


def test_the_recordings_go_once_closed_and_the_clips_stay(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
) -> None:
    """Only the episodes' clips are kept, as chosen for the setup's runs."""
    camera, _ = stream(values=(1,), video_dir=str(tmp_path))
    camera.start()
    camera.recordings[0].write_bytes(b"the stream")  # ffmpeg's, stood in
    camera.start_episode(0)
    camera.stop_episode()

    camera.close()

    assert not camera.recordings[0].exists(), "The recording is deleted"
    assert (tmp_path / "0000.mp4").exists(), "The episode's clip stays"


def test_close_waits_for_cut_startup_and_completion(
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    tmp_path: Path,
) -> None:
    """Overlapping shutdown waits for the clip before removing its source."""
    camera, _ = stream(values=(1,), video_dir=str(tmp_path))
    camera.start()
    recording = camera.recordings[0]
    recording.write_bytes(b"stream")
    camera.start_episode(7)
    starting = threading.Event()
    allow_start = threading.Event()
    shutdown_attempted = threading.Event()
    cutting = threading.Event()
    allow_cut = threading.Event()
    lock = camera._lock
    close_thread: threading.Thread | None = None
    shutdown_blocked: list[bool] = []

    class PausedThread(threading.Thread):
        """Hold the clip worker before it can be joined."""

        def start(self) -> None:
            """Wait until shutdown has attempted to acquire the lock."""
            starting.set()
            assert allow_start.wait(5), "The test must release clip startup."
            super().start()

    class ObservedLock:
        """Expose shutdown's first lock attempt without changing ordering."""

        def __enter__(self):
            if threading.current_thread() is close_thread:
                acquired = lock.acquire(blocking=False)
                shutdown_blocked.append(not acquired)
                shutdown_attempted.set()
                if not acquired:
                    lock.acquire()
            else:
                lock.acquire()

        def __exit__(self, *args):
            lock.release()

    def close() -> None:
        nonlocal close_thread
        close_thread = threading.current_thread()
        camera.close()

    def cut(source: Path, start: float, end: float, clip: Path) -> None:
        cutting.set()
        assert allow_cut.wait(5), "The test must release clip extraction."
        assert source.read_bytes() == b"stream", "Keep the source until cut."
        clip.write_bytes(b"clip")

    monkeypatch.setattr(camera, "_lock", ObservedLock())
    monkeypatch.setattr(camera, "_cut_clip", cut)
    monkeypatch.setattr(
        network_module, "threading", SimpleNamespace(Thread=PausedThread)
    )
    with ThreadPoolExecutor(max_workers=2) as workers:
        stop = workers.submit(camera.stop_episode)
        try:
            assert starting.wait(5), "The episode must reach clip startup."
            closing = workers.submit(close)
            assert shutdown_attempted.wait(5), "Shutdown must overlap startup."
            assert shutdown_blocked == [True], "Shutdown must wait for startup."
            allow_start.set()
            stop.result(timeout=5)
            assert cutting.wait(5), "The started clip must reach extraction."
            assert not closing.done(), "Shutdown must wait for extraction."
            assert recording.exists(), "The clip still needs its recording."
            allow_cut.set()
            closing.result(timeout=5)
        finally:
            allow_start.set()
            allow_cut.set()

    assert not recording.exists(), "Shutdown must remove the recording."
    assert (tmp_path / "0007.mp4").read_bytes() == b"clip", "Keep the clip."


def test_episode_callbacks_during_close_cannot_start_another_cut(
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
) -> None:
    """Callbacks arriving during final extraction cannot create new clips."""
    camera, _ = stream(values=(1,), video_dir=str(tmp_path))
    camera.start()
    camera.start_episode(7)
    cut_clip = camera._cut_clip

    def cut(source: Path, start: float, end: float, clip: Path) -> None:
        camera.start_episode(8)
        camera.stop_episode()
        cut_clip(source, start, end, clip)

    monkeypatch.setattr(camera, "_cut_clip", cut)
    camera.close()
    camera.start_episode(9)
    camera.stop_episode()
    camera.close()

    assert [c[3].name for c in cuts] == [
        "0007.mp4"
    ], "Only the episode already open at shutdown may be extracted."
    assert camera._cuts == [], "Closing must not schedule background cuts."


def test_an_episode_open_at_close_is_cut_up_to_the_close(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
) -> None:
    """A run that ends mid episode still keeps that episode's video."""
    camera, _ = stream(values=(1,), video_dir=str(tmp_path))
    camera.start()
    camera.start_episode(4)

    camera.close()

    assert [c[3] for c in cuts] == [
        tmp_path / "0004.mp4"
    ], f"The open episode is cut at close, got {cuts}"


@pytest.mark.parametrize(
    "video", [pytest.param(True, id="no-episode"), pytest.param(False)]
)
def test_nothing_is_cut_without_an_episode_or_a_video_dir(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
    video: bool,
) -> None:
    """No clip for a stop without a start, nor without a video_dir.

    A camera without a video_dir records nothing, whatever it is told.
    """
    camera, _ = stream(values=(1,), video_dir=str(tmp_path) if video else "")
    camera.start()
    if not video:
        camera.start_episode(1)
    camera.stop_episode()
    camera.close()

    assert cuts == [], f"Nothing to cut, got {cuts}"


def test_a_failed_cut_is_warned_about(
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
) -> None:
    """The run carries on without that episode's video, saying why."""

    def fail(*_: Any) -> None:
        raise RuntimeError("no such recording")

    monkeypatch.setattr(NetworkRecorder, "_cut_clip", fail)
    camera, _ = stream(values=(1,), video_dir=str(tmp_path))
    logger = MagicMock()
    camera._summary_logger = logger
    camera.start()
    camera.start_episode(7)
    camera.stop_episode()
    camera.close()

    warnings = " ".join(str(c[0][0]) for c in logger.warning.call_args_list)
    assert (
        "No video for episode 7: no such recording" in warnings
    ), f"Warned with the reason, got {warnings!r}"


def test_a_reconnect_mid_episode_is_warned_about(
    stream: Callable[..., tuple[NetworkRecorder, Path]],
    cuts: list[tuple[Any, ...]],
    tmp_path: Path,
) -> None:
    """The clip stops where the episode's connection did, and says so.

    It comes from the recording the episode began in; the warning means
    a short clip is explained, not left to be found.
    """
    camera, _ = stream(
        ending="fail", message="gone", reconnect_s=0.0, video_dir=str(tmp_path)
    )
    logger = MagicMock()
    camera._summary_logger = logger
    camera.start()
    camera.start_episode(3)
    for _ in range(2):  # the connection drops, and the next grab reconnects
        with pytest.raises(ConnectionError):
            camera.grab_image()
    camera.stop_episode()
    camera.close()

    assert [c[0] for c in cuts] == [
        tmp_path / "recording_000.mkv"
    ], f"Cut from the episode's first recording, got {cuts}"
    warnings = " ".join(str(c[0][0]) for c in logger.warning.call_args_list)
    assert "reconnected during episode 3" in warnings, warnings


@pytest.fixture
def wall_clock_recording(tmp_path: Path) -> Path:
    """A 6 s recording whose timestamps run from 1.7e9 s, as on the clock."""
    recording = tmp_path / "recording.mkv"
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
            str(recording),
        ],
        check=True,
    )
    return recording


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_cut_clip_cuts_a_recording_by_wall_clock(
    wall_clock_recording: Path, tmp_path: Path
) -> None:
    """2 s of the recording, by their wall-clock times, as an mp4 clip."""
    clip = tmp_path / "0007.mp4"

    NetworkRecorder(_config())._cut_clip(
        wall_clock_recording, 1700000002.0, 1700000004.0, clip
    )

    seconds = _duration(clip)
    assert seconds == pytest.approx(2.0, abs=0.2), f"2 s cut, got {seconds} s"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_cut_clip_raises_saying_why(tmp_path: Path) -> None:
    """A recording that cannot be read: no clip, and ffprobe's reason."""
    with pytest.raises(RuntimeError, match=r"missing\.mkv"):
        NetworkRecorder(_config())._cut_clip(
            tmp_path / "missing.mkv", 1.0, 2.0, tmp_path / "0001.mp4"
        )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_cut_clip_refuses_a_span_before_the_recording(
    wall_clock_recording: Path, tmp_path: Path
) -> None:
    """An episode over before the recording began has nothing to cut."""
    with pytest.raises(RuntimeError, match="began after the episode ended"):
        NetworkRecorder(_config())._cut_clip(
            wall_clock_recording, 1600000000.0, 1600000002.0, tmp_path / "x.mp4"
        )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_cut_clip_raises_when_the_clip_cannot_be_written(
    wall_clock_recording: Path, tmp_path: Path
) -> None:
    """A clip whose folder is not there: no clip, and ffmpeg's reason."""
    with pytest.raises(RuntimeError, match="No such file or directory"):
        NetworkRecorder(_config())._cut_clip(
            wall_clock_recording,
            1700000002.0,
            1700000004.0,
            tmp_path / "absent" / "0007.mp4",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("url", ""),
        ("video_dir", 3),
        ("ffmpeg", ""),
        ("ffprobe", " "),
        ("probe_size_bytes", 31),
        ("probe_size_bytes", True),
        ("probe_size_bytes", 500_000.0),
        ("analyze_duration_s", -1.0),
        ("analyze_duration_s", np.nan),
        ("stop_timeout_s", 0.0),
        ("clip_timeout_s", np.inf),
        ("clip_timeout_s", True),
        ("clip_flush_s", -0.1),
        ("timeout_s", 0.0),
        ("timeout_s", math.nan),
        ("timeout_s", True),
        ("skip_s", -1.0),
        ("skip_s", math.inf),
        ("reconnect_s", -0.5),
        ("frame_rate", 0),
        ("frame_rate", 1.5),
        ("frame_rate", True),
        ("frame_rate", np.inf),
        ("frame_rate", np.nan),
        ("image_width", None),
        ("image_height", None),
    ],
)
def test_a_config_the_camera_cannot_use_is_refused(
    field: str, value: object
) -> None:
    """Refused when built, naming the field."""
    with pytest.raises(ValueError, match=field):
        _config(**{field: value})


def test_the_network_model_is_built_by_get_camera(
    monkeypatch: pytest.MonkeyPatch, cameras: list[NetworkRecorder]
) -> None:
    """The registry names the network camera's class."""
    monkeypatch.setattr(camera_module, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(network_module.shutil, "which", lambda name: name)

    built = get_recorder(_config())

    assert isinstance(built, NetworkRecorder), type(built).__name__
    cameras.append(built)


def test_closed_output_does_not_leave_a_stuck_decoder_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decoder that closes stdout but hangs is reported and disconnected."""
    monkeypatch.setattr(network_module.shutil, "which", lambda name: name)
    camera = NetworkRecorder(_config())
    process = MagicMock()
    process.wait.side_effect = subprocess.TimeoutExpired("ffmpeg", 1)
    connection = network_module._Connection(process, MagicMock())
    camera._connection = connection
    monkeypatch.setattr(
        camera,
        "_read_frame",
        lambda conn: (_ for _ in ()).throw(
            ConnectionError(camera._reason(conn))
        ),
    )
    disconnect = MagicMock()
    monkeypatch.setattr(camera, "_disconnect", disconnect)
    with pytest.raises(ConnectionError, match="without exiting"):
        camera.grab_image()
    disconnect.assert_called_once_with(connection)


def test_video_requires_ffprobe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing clip metadata support fails before connecting to the camera."""
    monkeypatch.setattr(
        network_module.shutil,
        "which",
        lambda name: None if name == "ffprobe" else name,
    )
    with pytest.raises(RuntimeError, match="ffprobe"):
        NetworkRecorder(_config(video_dir=str(tmp_path)))

"""Acquire frames and episode video from a network stream."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import goggles as gg
import numpy as np

from flowgames.recording.network.config import NetworkRecordingConfig


def _last_line(text: str) -> str:
    """Return the final output line, or an empty string."""
    lines = text.strip().splitlines()
    return lines[-1].strip() if lines else ""


@dataclass
class _Connection:
    """Decoder process, diagnostic output, and first-frame timestamp."""

    process: subprocess.Popen[bytes]
    errors: IO[bytes]
    first_frame_at: float | None = None
    progress_at: float = field(default_factory=time.monotonic)
    timestamp_us: int | None = None
    progress: bytes = b""


@dataclass(frozen=True)
class _Episode:
    """Episode index, wall-clock start, and source recording index."""

    number: int
    start: float
    recording: int


class NetworkRecorder:
    """Acquire snapshots or copy encoded video from one stream connection.

    Image mode decodes grayscale frames at the configured size and rate,
    discarding the initial ``skip_s`` interval. Video mode copies packets
    without decoding images; episode boundaries use wall-clock timestamps.
    Failed reads reconnect after ``reconnect_s``. Closing ends acquisition
    and finishes pending clips, retaining sources when extraction fails.
    """

    hw: bool = True

    def __init__(self, config: NetworkRecordingConfig) -> None:
        """Initialize stream configuration and recording state.

        Args:
            config: The network camera's configuration.

        Raises:
            RuntimeError: If ffmpeg, which reads the stream, is not
                installed.
        """
        self._summary_logger = gg.get_logger(
            "flowgames.recording.network.hw",
            scope="flowgames.recording.network.hw",
        )
        assert (
            config.image_width is not None and config.image_height is not None
        ), "NetworkRecordingConfig guarantees the frame size"
        self.ffmpeg = config.ffmpeg
        self.ffprobe = config.ffprobe
        self.probe_size_bytes = config.probe_size_bytes
        self.analyze_duration_s = float(config.analyze_duration_s)
        self.stop_timeout_s = float(config.stop_timeout_s)
        self.clip_flush_s = float(config.clip_flush_s)
        self.clip_timeout_s = float(config.clip_timeout_s)
        self.url = config.url
        self.timeout_s = float(config.timeout_s)
        self.skip_s = float(config.skip_s)
        self.reconnect_s = float(config.reconnect_s)
        self.frame_rate = int(config.frame_rate)
        self.image_width = int(config.image_width)
        self.image_height = int(config.image_height)
        self.video_dir = Path(config.video_dir) if config.video_dir else None
        # The connections' recordings, in order.
        self.recordings: list[Path] = []
        self._lock = threading.Lock()
        self._connection: _Connection | None = None
        self._closed_at: float | None = None
        self._closed = False
        self._episode: _Episode | None = None
        self._cuts: list[threading.Thread] = []
        self._retained: set[Path] = set()

        program = self._command()[0]
        if shutil.which(program) is None:
            raise RuntimeError(
                f"No {program} on this machine: the network camera reads "
                f"its stream ({self.url}) through it."
            )
        if self.video_dir is not None and shutil.which(self.ffprobe) is None:
            raise RuntimeError(
                f"Video capture requires {self.ffprobe} "
                "to locate episode clips."
            )
        if self.video_dir is not None:
            self.video_dir.mkdir(parents=True, exist_ok=True)
        self._summary_logger.info(
            f"Network camera at {self.url}: {self.image_width} x "
            f"{self.image_height} px, {self.frame_rate} frame(s) a second, "
            f"{self.timeout_s:g} s to wait for one; episode videos in "
            f"{self.video_dir or 'none'}."
        )

    def _command(self, recording: Path | None = None) -> list[str]:
        """Decode snapshots, or copy packets and report recording progress."""
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-probesize",
            str(self.probe_size_bytes),
            "-analyzeduration",
            str(int(self.analyze_duration_s * 1_000_000)),
            *self._input_args(),
            "-copyts",
        ]
        if recording is not None:
            command += [
                "-map",
                "0:v",
                *self._recording_codec(),
                "-f",
                "matroska",
                "-cluster_time_limit",
                "1000",
                str(recording),
                "-progress",
                "pipe:1",
                "-stats_period",
                "0.5",
            ]
            return command
        return [
            *command,
            "-map",
            "0:v",
            "-vf",
            f"fps={self.frame_rate},scale={self.image_width}:{self.image_height}",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ]

    def _input_args(self) -> list[str]:
        """Read the stream with wall-clock timestamps."""
        return ["-use_wallclock_as_timestamps", "1", "-i", self.url]

    def _recording_codec(self) -> list[str]:
        """Keep the stream's encoded packets."""
        return ["-c", "copy"]

    def poll(self) -> bool:
        """Check packet recording progress, reconnecting after a stalled stream.

        Returns:
            Whether this connection has recorded any video frames.

        Raises:
            ConnectionError: If recording ended, stalled, or was closed.
        """
        with self._lock:
            if self._closed:
                raise ConnectionError("The recorder is closed.")
            if self._connection is None:
                self._connect()
            connection = self._connection
        assert connection is not None, "Connected above"
        try:
            if connection.process.poll() is not None:
                raise ConnectionError(self._reason(connection))
            stdout = connection.process.stdout
            assert stdout is not None, "Recording progress uses stdout"
            fd = stdout.fileno()
            if select.select([fd], [], [], 0)[0]:
                data = os.read(fd, 4096)
                if not data:
                    raise ConnectionError(
                        "The recorder closed its progress output."
                    )
                connection.progress += data
                lines = connection.progress.split(b"\n")
                connection.progress = lines.pop()
                for line in lines:
                    # Stream-copy outputs need not report a frame count.
                    key, _, value = line.partition(b"=")
                    if key == b"out_time_us" and value != b"N/A":
                        timestamp_us = int(value)
                        if (
                            connection.timestamp_us is None
                            or timestamp_us > connection.timestamp_us
                        ):
                            connection.timestamp_us = timestamp_us
                            connection.progress_at = time.monotonic()
            if time.monotonic() - connection.progress_at >= self.timeout_s:
                raise ConnectionError(
                    f"No recorded frames within {self.timeout_s:g} s"
                )
            return connection.timestamp_us is not None
        except (ConnectionError, OSError, ValueError) as error:
            with self._lock:
                self._disconnect(connection)
            raise ConnectionError(str(error)) from error

    def start(self) -> None:
        """Connect to the stream before acquisition starts."""
        with self._lock:
            if self._connection is None and not self._closed:
                self._connect()

    def grab_image(self) -> np.ndarray:
        """Return the next frame, reconnecting as needed.

        Returns:
            The frame, greyscale, at the configured size.

        Raises:
            ConnectionError: If no frame comes: the camera is closed, or
                the stream failed, ended mid frame or sent nothing within
                ``timeout_s``. The connection is closed; the next grab
                opens a new one.
        """
        with self._lock:
            if self._closed:
                raise ConnectionError(f"The camera at {self.url} is closed.")
            if self._connection is None:
                self._connect()
            connection = self._connection
        assert connection is not None, "Connected above"

        try:
            data = self._read_frame(connection)
            while self._stale(connection):
                data = self._read_frame(connection)
        except ConnectionError:
            with self._lock:
                self._disconnect(connection)
            raise
        except (OSError, ValueError) as e:
            with self._lock:
                self._disconnect(connection)
            message = (
                f"The recorder at {self.url} is closed."
                if self._closed
                else f"Cannot read {self.url}: {e}"
            )
            raise ConnectionError(message) from e
        return np.frombuffer(data, dtype=np.uint8).reshape(
            self.image_height, self.image_width
        )

    def _stale(self, connection: _Connection) -> bool:
        """Check whether the frame belongs to the startup discard interval."""
        now = time.monotonic()
        if connection.first_frame_at is None:
            connection.first_frame_at = now
        return now - connection.first_frame_at < self.skip_s

    def _read_frame(self, connection: _Connection) -> bytes:
        """Read a complete frame within the configured timeout.

        Raises:
            ConnectionError: If the stream ends first (with ffmpeg's
                reason) or the time runs out.
        """
        stdout = connection.process.stdout
        assert stdout is not None, "ffmpeg writes its frames to a pipe"
        fd = stdout.fileno()
        deadline = time.monotonic() + self.timeout_s
        chunks: list[bytes] = []
        missing = self.image_width * self.image_height
        while missing:
            ready, _, _ = select.select(
                [fd], [], [], max(0.0, deadline - time.monotonic())
            )
            if not ready:
                raise ConnectionError(
                    f"no frame from {self.url} within {self.timeout_s:g} s"
                )
            chunk = os.read(fd, missing)
            if not chunk:
                raise ConnectionError(
                    f"no frame from {self.url}: {self._reason(connection)}"
                )
            chunks.append(chunk)
            missing -= len(chunk)
        return b"".join(chunks)

    def _reason(self, connection: _Connection) -> str:
        """Describe decoder failure from stderr or the exit status."""
        try:
            code = connection.process.wait(timeout=self.stop_timeout_s)
        except subprocess.TimeoutExpired:
            return "the decoder closed its output without exiting"
        connection.errors.seek(0)
        message = _last_line(connection.errors.read().decode(errors="replace"))
        return message or f"the stream ended (exit {code})"

    def _connect(self) -> None:
        """Start the decoder after the configured reconnect delay."""
        if self._closed_at is not None:
            time.sleep(
                max(0.0, self._closed_at + self.reconnect_s - time.monotonic())
            )
        recording = None
        if self.video_dir is not None:
            recording = (
                self.video_dir / f"recording_{len(self.recordings):03d}.mkv"
            )
            self.recordings.append(recording)
        errors = tempfile.TemporaryFile()
        try:
            process = subprocess.Popen(
                self._command(recording),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errors,
            )
        except OSError:
            errors.close()
            if recording is not None:
                self.recordings.pop()
            raise
        self._connection = _Connection(process, errors)
        self._summary_logger.debug(f"Connected to {self.url}.")

    def _disconnect(self, connection: _Connection) -> None:
        """Stop the decoder and record the disconnect time."""
        if connection is not self._connection:
            return
        self._connection = None
        process = connection.process
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=self.stop_timeout_s)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        assert process.stdout is not None, "ffmpeg writes its frames to a pipe"
        process.stdout.close()
        connection.errors.close()
        self._closed_at = time.monotonic()

    def start_episode(self, episode: int) -> None:
        """Record the start time and source file for an episode clip.

        Args:
            episode: The episode's number, its clip's name.
        """
        if self.video_dir is None:
            return
        with self._lock:
            if self._closed:
                return
            # The recording now being written, else the next one.
            current = len(self.recordings) - (self._connection is not None)
            self._episode = _Episode(episode, time.time(), current)

    def stop_episode(self) -> None:
        """Extract the completed episode clip in a background thread."""
        with self._lock:
            if self._closed:
                return
            episode, self._episode = self._episode, None
            self._cuts = [cut for cut in self._cuts if cut.is_alive()]
            if episode is None:
                return
            cut = threading.Thread(
                target=self._cut,
                args=(episode, time.time(), self.clip_flush_s),
                daemon=True,
            )
            # Shutdown must see only started threads, with none added later.
            cut.start()
            self._cuts.append(cut)

    def _cut(self, episode: _Episode, end: float, delay_s: float) -> None:
        """Extract an episode clip after the recording flush delay."""
        time.sleep(delay_s)
        assert self.video_dir is not None, "Episodes are marked with video"
        clip = self.video_dir / f"{episode.number:04d}.mp4"
        with self._lock:
            recordings = list(self.recordings)
        if len(recordings) - 1 > episode.recording:
            self._summary_logger.warning(
                f"The stream reconnected during episode {episode.number}: "
                "its video ends where its first connection did."
            )
        try:
            if episode.recording >= len(recordings):
                raise RuntimeError("the stream was not recorded")
            self._cut_clip(
                recordings[episode.recording], episode.start, end, clip
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            with self._lock:
                self._retained.update(recordings[episode.recording :])
            self._summary_logger.warning(
                f"No video for episode {episode.number}: {e}. "
                "Source recordings retained for recovery."
            )
            return
        self._summary_logger.info(
            f"Episode {episode.number}'s video: {clip} "
            f"({end - episode.start:.1f} s)."
        )

    def _cut_clip(
        self, recording: Path, start: float, end: float, clip: Path
    ) -> None:
        """Extract an episode clip using stream copy and wall-clock timestamps.

        Timestamps use the wall clock. Stream-copy seeking follows keyframes,
        so boundaries are approximate; missing or buffered data can shorten a
        clip. A span beginning before the recording starts is clipped to it.
        At least one video packet must overlap the requested span.

        Args:
            recording: The stream's recording.
            start: The span's start, on the wall clock (s since the epoch).
            end: The span's end, on the wall clock.
            clip: Where the clip goes.

        Raises:
            RuntimeError: If the recording has no start time, holds none of
                the span, or ffprobe or ffmpeg fails, saying why.
        """
        probe = subprocess.run(
            [
                self.ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-read_intervals",
                f"{start:.6f}%{end:.6f}",
                "-show_entries",
                "format=start_time:packet=pts_time,duration_time",
                "-of",
                "json",
                str(recording),
            ],
            capture_output=True,
            text=True,
            timeout=self.clip_timeout_s,
            check=False,
        )
        if probe.returncode != 0 or not probe.stdout.strip():
            raise RuntimeError(
                _last_line(probe.stderr) or f"no start time in {recording}"
            )
        try:
            metadata = json.loads(probe.stdout)
            began = float(metadata.get("format", {}).get("start_time", "nan"))
        except ValueError as error:
            raise RuntimeError(f"no valid start time in {recording}") from error
        if not np.isfinite(began):
            raise RuntimeError(f"no valid start time in {recording}")
        if end <= began:
            raise RuntimeError(f"{recording} began after the episode ended")
        # Seeking can return an earlier keyframe even beyond the source's end.
        # Inspect packets: live Matroska files have no reliable duration yet.
        for packet in metadata.get("packets", []):
            try:
                timestamp = float(packet["pts_time"])
                duration = float(packet.get("duration_time", 0))
            except (KeyError, ValueError):
                continue
            if not np.isfinite(timestamp) or not np.isfinite(duration):
                continue
            if timestamp < end and (
                timestamp >= start or timestamp + duration > start
            ):
                break
        else:
            raise RuntimeError(f"{recording} does not overlap the episode")
        temporary = clip.with_suffix(".partial.mp4")
        try:
            cut = subprocess.run(
                [
                    self.ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-ss",
                    f"{max(0.0, start - began):.3f}",
                    "-i",
                    str(recording),
                    "-map",
                    "0:v:0",
                    "-t",
                    f"{end - max(start, began):.3f}",
                    "-c",
                    "copy",
                    "-y",
                    str(temporary),
                ],
                capture_output=True,
                text=True,
                timeout=self.clip_timeout_s,
                check=False,
            )
            if cut.returncode != 0:
                raise RuntimeError(
                    _last_line(cut.stderr)
                    or f"ffmpeg ended with {cut.returncode}"
                )
            if not temporary.exists() or temporary.stat().st_size == 0:
                raise RuntimeError("ffmpeg produced no video")
            temporary.replace(clip)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self) -> None:
        """Stop acquisition, finish clips, and remove temporary recordings."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._connection is not None:
                self._disconnect(self._connection)
            episode, self._episode = self._episode, None
            cuts = tuple(self._cuts)
        if episode is not None:
            self._cut(episode, time.time(), 0.0)
        for cut in cuts:
            cut.join()
        for recording in self.recordings:
            if recording not in self._retained:
                recording.unlink(missing_ok=True)

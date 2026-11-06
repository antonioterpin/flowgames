"""Episode recording lifecycle and snapshot scheduling."""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import get_loggers, log_payload
from flowgames.recording.config import RecordingConfig
from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.recorder import Recorder, get_recorder
from flowgames.utils import to_scalar
from flowgames.validation import is_number


@dataclass
class _Snapshot:
    """One episode's deadline and capture state on the monotonic clock."""

    number: int
    deadline: float
    captured: bool = False


class RecordingNode(ComponentNode):
    """Record episode artifacts without image publication or PIV processing."""

    def __init__(
        self,
        *,
        name: str,
        command_topic: str,
        info_topic: str,
        first_episode_number: int,
        config: RecordingConfig,
        network_config: TinyNetworkConfig,
        recorder: Recorder | None = None,
    ) -> None:
        """Bind recording to lifecycle commands."""
        self.name = name
        self.command_topic = command_topic
        self.episode_number = first_episode_number
        self.config = config
        self.recorder = recorder
        self._stop = threading.Event()
        self._stop_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._first_frame = threading.Event()
        self._episode_lock = threading.RLock()
        self._snapshot: _Snapshot | None = None
        self._worker_error: str | None = None
        self._last_error: str | None = None
        self._worker = threading.Thread(target=self._acquire, daemon=True)
        self.set_loggers()
        super().__init__(
            name=name, network_config=network_config, info_topic=info_topic
        )

    @property
    def stopping(self) -> bool:
        """Whether shutdown has been requested."""
        return self._stop.is_set()

    def set_loggers(self) -> None:
        """Refresh the node's component loggers."""
        summary, episodic = get_loggers()
        self._summary_logger = summary or gg.get_logger(
            "flowgames.recording", scope="flowgames.recording"
        )
        self._episodic_logger = episodic or self._summary_logger

    def start(self) -> None:
        """Start acquisition and recording monitoring."""
        self._worker.start()

    def startup(self, shutdown_requested: Callable[[], bool]) -> bool:
        """Wait for useful input, honoring optional capture and shutdown.

        Returns:
            Whether startup completed rather than being interrupted.

        Raises:
            RuntimeError: When a required recorder has no input by its deadline.
        """
        self.start()
        deadline = time.monotonic() + self.config.first_frame_timeout_s
        while not self._first_frame.is_set():
            if self.stopping or shutdown_requested():
                return False
            if self._worker_error or time.monotonic() >= deadline:
                message = (
                    self._worker_error
                    or self._last_error
                    or "No recording input before startup timeout"
                )
                if self.config.required:
                    raise RuntimeError(message)
                self._summary_logger.warning(message)
                return True
            self._stop.wait(0.01)
        return True

    def _acquire(self) -> None:
        """Acquire snapshots or monitor packet progress until shutdown."""
        try:
            if self.recorder is None:
                self.recorder = get_recorder(
                    NetworkRecordingConfig.from_config(
                        self.config.camera_config
                    )
                )
            recorder = self.recorder
            recorder.start()
            while not self.stopping:
                try:
                    if self.config.mode == "image":
                        frame = recorder.grab_image()
                        received_at = time.perf_counter()
                        self._first_frame.set()
                        self.capture(frame, received_at=received_at)
                    else:
                        if recorder.poll():
                            self._first_frame.set()
                        self._stop.wait(0.05)
                    self._last_error = None
                except ConnectionError as error:
                    self._last_error = str(error)
                    if not self.stopping:
                        self._summary_logger.warning(
                            f"Recording input unavailable: {error}"
                        )
                    self._stop.wait(0.05)
        except Exception as error:
            self._worker_error = str(error)
            self._summary_logger.error(f"Recording worker stopped: {error}")
        finally:
            # Release a source constructed after shutdown began too.
            self._close_recorder()

    def capture(self, frame: np.ndarray, *, received_at: float) -> None:
        """Store one eligible snapshot while its episode is active."""
        with self._episode_lock:
            snapshot = self._snapshot
            if (
                snapshot is None
                or snapshot.captured
                or received_at < snapshot.deadline
            ):
                return
            log_payload(
                value=frame,
                prefix=f"{self.name}/{snapshot.number:04d}",
                kind="image",
                wandb=False,
                format="jpg",
                with_step=False,
            )
            snapshot.captured = True

    def on_cmd(self, cmd_dict: dict) -> None:
        """Mark recording boundaries before acknowledging commands."""
        cmd = FlowGamesCmd.from_dict(cmd_dict)
        if cmd.command == "stop":
            with self._episode_lock:
                self._snapshot = None
            super().on_cmd(cmd_dict)
            return
        with self._episode_lock:
            if cmd.command == "start_episode":
                try:
                    started = to_scalar(cmd.data.get("episode_start_time"))
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        "episode_start_time must be a finite number."
                    ) from error
                if not is_number(started):
                    raise ValueError(
                        "episode_start_time must be a finite number."
                    )
                cmd_dict = {
                    **cmd_dict,
                    "data": {**cmd.data, "episode_start_time": started},
                }
                if self.recorder is not None:
                    self.recorder.start_episode(self.episode_number)
                if self.config.mode == "image":
                    self._snapshot = _Snapshot(
                        self.episode_number,
                        float(started) + self.config.capture_at_s,
                    )
            elif cmd.command == "stop_episode":
                if self._snapshot is not None and not self._snapshot.captured:
                    self._summary_logger.warning(
                        f"No image for episode {self._snapshot.number}."
                    )
                self._snapshot = None
                if self.recorder is not None:
                    self.recorder.stop_episode()
            super().on_cmd(cmd_dict)

    def check_health(self) -> None:
        """Fail required recording if its acquisition worker terminated."""
        if self.config.required and self._worker_error:
            raise RuntimeError(self._worker_error)

    def _close_recorder(self) -> None:
        """Wait for any concurrent source finalization to finish."""
        with self._close_lock:
            if self.recorder is not None:
                self.recorder.close()

    def stop(self) -> None:
        """Wait for acquisition and artifact finalization on every shutdown."""
        with self._stop_lock:
            if self.stopping:
                return
            self._stop.set()
            with self._episode_lock:
                self._snapshot = None
            try:
                self._close_recorder()
            finally:
                if self._worker.is_alive():
                    self._worker.join(timeout=2.0)
                    if self._worker.is_alive():
                        self._summary_logger.warning(
                            "Recording worker did not stop within 2 s."
                        )

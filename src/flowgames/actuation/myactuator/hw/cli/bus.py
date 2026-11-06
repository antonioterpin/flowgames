"""CAN bus wrapper for MyActuator motor control."""

from __future__ import annotations

import contextlib
import importlib
import time
from collections.abc import Callable
from typing import Any

from flowgames.actuation.myactuator.hw.protocol import tx_id
from flowgames.can import (
    ERROR_FRAME_FLAG,
    CanBitrate,
    CanBusLock,
    to_canlib_bitrate,
)

# ERROR_FRAME_FLAG is re-exported (see __all__) so the CLI's parser and pure
# helpers read the flag without importing a module that loads the native
# Kvaser library; the backend loads only when a bus is actually constructed.


def _load_canlib_backend() -> tuple[Any, Any]:
    """Load the Kvaser Python/native backend or raise a regular exception.

    Returns:
        The backend's CAN frame type and ``canlib`` module.

    Raises:
        RuntimeError: If the Python package or native Kvaser library cannot be
            loaded.
    """
    try:
        # Loaded through importlib, not imported: the vendor's dll loader
        # calls exit(1) when libcanlib is absent, and the tests intercept
        # this call to cover that path without aborting the process.
        package = importlib.import_module("canlib")
        return package.Frame, package.canlib
    except (Exception, SystemExit) as error:
        raise RuntimeError(
            "Unable to load the Kvaser CAN backend. Install both the canlib "
            "Python package and its native libcanlib.so dependency."
        ) from error


def monotonic_time() -> float:
    """Return the current monotonic clock time."""
    return time.perf_counter()


def maybe_write_sync(ch, timeout_ms: int = 20) -> None:
    """Flush queued TX frames if supported by the backend."""
    write_sync = getattr(ch, "writeSync", None)
    if callable(write_sync):
        write_sync(timeout_ms)


class MyActuatorBus:
    """Context-managed wrapper around a Kvaser CAN channel for MyActuator.

    The CLI is an operator tool, so the bus holds the operator lock on its
    channel while open (:class:`flowgames.can.CanBusLock`): it is refused
    during a FlowGames run, and keeps a run from starting meanwhile.
    """

    def __init__(self, channel: int, bitrate: CanBitrate):
        """Initialize with a Kvaser channel index and CAN bitrate."""
        self._frame_type, self._canlib = _load_canlib_backend()
        self.channel = channel
        self.bitrate = to_canlib_bitrate(bitrate)
        self.ch = None
        self._lock = CanBusLock(channel, "operator")

    def __enter__(self) -> MyActuatorBus:
        """Take the operator lock, open the CAN channel and go bus-on.

        If the channel will not open or go bus-on, the handle is closed and
        the lock released before the error propagates.

        Raises:
            CanBusBusyError: If a FlowGames run or another operator tool is
                using the channel; nothing is sent.
        """
        self._lock.acquire()
        try:
            self.ch = self._canlib.openChannel(self.channel)
            self.ch.setBusParams(self.bitrate)
            self.ch.busOn()
            # Read status to clear stale error flags from previous sessions.
            self.ch.readStatus()
        except BaseException:
            if self.ch is not None:
                with contextlib.suppress(Exception):
                    self.ch.close()
            self.ch = None
            self._lock.release()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Go bus-off, close the CAN channel and release the lock."""
        try:
            if self.ch is not None:
                try:
                    self.ch.busOff()
                finally:
                    self.ch.close()
        finally:
            self.ch = None
            self._lock.release()

    def read_status(self):
        """Read and return the current CAN bus status flags."""
        assert self.ch is not None, (
            "CAN channel is None in read_status; use the bus as a context"
            " manager"
        )
        return self.ch.readStatus()

    def write(self, arb_id: int, payload: bytes) -> None:
        """Send a CAN frame with the given arbitration ID and 8-byte payload."""
        assert (
            self.ch is not None
        ), "CAN channel is None in write; use the bus as a context manager"
        self.ch.write(
            self._frame_type(id_=arb_id, data=bytearray(payload), dlc=8)
        )

    def write_motor(self, motor_id: int, payload: bytes) -> None:
        """Send a CAN frame addressed to the given motor ID."""
        self.write(tx_id(motor_id), payload)

    def flush_tx(self, timeout_ms: int = 20) -> None:
        """Flush queued TX frames on the underlying channel."""
        maybe_write_sync(self.ch, timeout_ms=timeout_ms)

    def read_frame(self, timeout_ms: int = 100):
        """Read a single CAN frame, returning None on timeout."""
        assert (
            self.ch is not None
        ), "CAN channel is None in read_frame; use the bus as a context manager"
        try:
            return self.ch.read(timeout=max(0, int(timeout_ms)))
        except self._canlib.CanNoMsg:
            return None

    def drain(self, duration_ms: int = 100) -> None:
        """Discard all incoming frames for the given duration."""
        deadline = monotonic_time() + duration_ms / 1000.0
        while monotonic_time() < deadline:
            _ = self.read_frame(timeout_ms=10)

    def wait_for(
        self,
        predicate: Callable[[Any], bool],
        timeout_s: float,
        ignore_error_frames: bool = True,
    ):
        """Block until a frame matches the predicate or the timeout elapses."""
        deadline = monotonic_time() + timeout_s
        while monotonic_time() < deadline:
            remaining_ms = max(1, int((deadline - monotonic_time()) * 1000))
            f = self.read_frame(timeout_ms=min(100, remaining_ms))
            if f is None:
                continue
            if ignore_error_frames and (f.flags & ERROR_FRAME_FLAG):
                continue
            if predicate(f):
                return f
        return None


__all__ = [
    "ERROR_FRAME_FLAG",
    "MyActuatorBus",
    "maybe_write_sync",
    "monotonic_time",
]

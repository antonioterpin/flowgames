"""CAN bus wrapper for MyActuator motor control."""

from __future__ import annotations

import time
from collections.abc import Callable

from canlib import Frame, canlib
from canlib.canlib import MessageFlag

from flowgames.actuation.hw.myactuator.protocol import (
    tx_id,
)


def monotonic_time() -> float:
    """Return the current monotonic clock time."""
    return time.perf_counter()


def maybe_write_sync(ch, timeout_ms: int = 20) -> None:
    """Flush queued TX frames if supported by the backend."""
    write_sync = getattr(ch, "writeSync", None)
    if callable(write_sync):
        write_sync(timeout_ms)


class MyActuatorBus:
    """Context-managed wrapper around a Kvaser CAN channel for MyActuator."""

    def __init__(self, channel: int, bitrate: int):
        """Initialize with Kvaser channel index and CAN bitrate constant."""
        self.channel = channel
        self.bitrate = bitrate
        self.ch = None

    def __enter__(self) -> MyActuatorBus:
        """Open the CAN channel and go bus-on."""
        self.ch = canlib.openChannel(self.channel)
        self.ch.setBusParams(self.bitrate)
        self.ch.busOn()
        # Read status to clear stale error flags from previous sessions.
        self.ch.readStatus()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Go bus-off and close the CAN channel."""
        if self.ch is not None:
            try:
                self.ch.busOff()
            finally:
                self.ch.close()
        self.ch = None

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
        self.ch.write(Frame(id_=arb_id, data=bytearray(payload), dlc=8))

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
        except canlib.CanNoMsg:
            return None

    def drain(self, duration_ms: int = 100) -> None:
        """Discard all incoming frames for the given duration."""
        deadline = monotonic_time() + duration_ms / 1000.0
        while monotonic_time() < deadline:
            _ = self.read_frame(timeout_ms=10)

    def wait_for(
        self,
        predicate: Callable[[Frame], bool],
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
            if ignore_error_frames and (f.flags & MessageFlag.ERROR_FRAME):
                continue
            if predicate(f):
                return f
        return None


__all__ = [
    "MyActuatorBus",
    "maybe_write_sync",
    "monotonic_time",
]

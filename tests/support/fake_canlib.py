"""A fake Kvaser canlib stack for MyActuator driver tests.

Exposes a *real* ``CanNoMsg`` exception class (not a generic ``Exception``)
so the actuator's "only a timeout is benign" contract is actually
exercised, plus ``patch_canlib`` to point the driver's canlib references at
a fake module so no Kvaser driver is required, and ``a2_reply`` to build
the motor status payload every fake channel answers probes with.
"""

from __future__ import annotations

import queue
import struct
import threading
import time
from typing import Any

import pytest

# canlib ChannelCap.VIRTUAL, read from ChannelData.channel_cap.
VIRTUAL_CAP = 0x00010000
# canlib MessageFlag.ERROR_FRAME, carried on Frame.flags for bus-error frames.
ERROR_FRAME = 0x20
# canlib MessageFlag.EXT, carried on Frame.flags for 29-bit identifiers.
EXT = 0x0004


def a2_reply(
    speed_dps: int, temp_c: int = 30, iq_raw: int = 0, angle: int = 0
) -> bytes:
    """Build an A2 (speed command) status payload as a motor sends it."""
    return bytes(
        [
            0xA2,
            temp_c & 0xFF,
            *struct.pack("<h", iq_raw),
            *struct.pack("<h", speed_dps),
            *struct.pack("<H", angle),
        ]
    )


class FakeCanNoMsgError(Exception):
    """Stand-in for canlib.canlib.CanNoMsg (the read-timeout signal)."""


class FakeFrame:
    """Minimal canlib.Frame: stores the fields the actuator/RX read."""

    def __init__(
        self,
        id_: int = 0,
        data: Any = b"",
        dlc: int = 0,
        flags: int = 0,
        timestamp: int | None = None,
        **_: Any,
    ) -> None:
        """Store the frame's arbitration id, payload, dlc, and flags."""
        self.id = id_
        self.data = data
        self.dlc = dlc
        self.flags = flags
        self.timestamp = timestamp


class FakeChannel:
    """Thread-safe fake Kvaser channel backed by an RX queue."""

    def __init__(self) -> None:
        """Initialize an empty RX queue and write log."""
        self._rx: queue.Queue[FakeFrame] = queue.Queue()
        self.writes: list[FakeFrame] = []
        self.bus_on = False
        self.bus_off_calls = 0
        self.close_calls = 0
        self._read_error: BaseException | None = None
        # Deterministic RX synchronization. The reader (the actuator's RX
        # thread) strictly alternates read -> handle -> read, so a frame or
        # injected error handed out by read() is fully *handled* (decoded or
        # deliberately ignored) as soon as a LATER read() call has started.
        # ``_reads_started`` counts read() entries; each dispatched frame /
        # error records the ``_reads_started`` value at dispatch time.
        self._rx_activity = threading.Condition()
        self._reads_started = 0
        self._frame_marks: list[int] = []
        self._error_marks: list[int] = []

    # --- TX ---
    def setBusParams(self, *_: Any, **__: Any) -> None:
        """No-op (bus params are irrelevant to the fake)."""

    def busOn(self) -> None:
        """Mark the channel as bus-on."""
        self.bus_on = True

    def busOff(self) -> None:
        """Record a bus-off and mark the channel bus-off."""
        self.bus_off_calls += 1
        self.bus_on = False

    def close(self) -> None:
        """Record a channel close."""
        self.close_calls += 1

    def write(self, frame: FakeFrame) -> None:
        """Append a written frame to the write log."""
        self.writes.append(frame)

    def writeSync(self, *_: Any, **__: Any) -> None:
        """No-op TX flush."""

    def readTimer(self) -> int:
        """Return a wrapping millisecond channel clock, like CANlib."""
        return int(time.monotonic() * 1000) & 0xFFFFFFFF

    def readStatus(self) -> int:
        """Return a clean bus status (no-op flag clear for the fake)."""
        return 0

    # --- RX ---
    def read(self, timeout: int = 0) -> FakeFrame:
        """Return a queued frame, a pending error, or raise CanNoMsg."""
        with self._rx_activity:
            self._reads_started += 1
            self._rx_activity.notify_all()
        if self._read_error is not None:
            err, self._read_error = self._read_error, None
            with self._rx_activity:
                self._error_marks.append(self._reads_started)
                self._rx_activity.notify_all()
            raise err
        try:
            frame = self._rx.get(timeout=max(timeout, 1) / 1000.0)
        except queue.Empty:
            raise FakeCanNoMsgError() from None
        with self._rx_activity:
            self._frame_marks.append(self._reads_started)
            self._rx_activity.notify_all()
        return frame

    # --- test helpers ---
    def push(self, frame: FakeFrame) -> None:
        """Enqueue a frame for the RX thread to read."""
        if frame.timestamp is None:
            frame.timestamp = self.readTimer()
        self._rx.put(frame)

    def raise_once(self, exc: BaseException) -> None:
        """Make the next read() raise ``exc`` once."""
        self._read_error = exc

    def _wait_handled(
        self, marks: list[int], n: int, timeout: float, what: str
    ) -> None:
        """Block until the n-th dispatched item has been fully handled."""
        deadline = time.monotonic() + timeout
        with self._rx_activity:
            while not (len(marks) >= n and self._reads_started > marks[n - 1]):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        f"RX thread did not finish handling {n} {what} "
                        f"within {timeout}s"
                    )
                self._rx_activity.wait(remaining)

    def wait_frames_handled(self, n: int = 1, timeout: float = 2.0) -> None:
        """Block until the reader has fully handled >= n queued frames.

        "Handled" means the reader came back for the next read() after
        the frame was returned -- i.e. decoding/ignoring is complete, so
        an assertion made now cannot pass merely because the frame is
        still in flight.
        """
        self._wait_handled(self._frame_marks, n, timeout, "frame(s)")

    def wait_errors_handled(self, n: int = 1, timeout: float = 2.0) -> None:
        """Block until the reader has fully handled >= n injected errors."""
        self._wait_handled(self._error_marks, n, timeout, "injected error(s)")


class FakeChannelData:
    """canlib.ChannelData stand-in exposing channel_cap."""

    def __init__(self, cap: int) -> None:
        """Store the channel capability bitmask."""
        self.channel_cap = cap


class FakeCanlib:
    """canlib module stand-in returning a single shared channel."""

    CanNoMsg = FakeCanNoMsgError

    def __init__(self, channel: FakeChannel, n_channels: int = 2) -> None:
        """Wire the fake module to a single shared channel."""
        self._channel = channel
        self._n = n_channels
        self.channel_caps: list[int] = [0] * n_channels

    def openChannel(self, *_: Any, **__: Any) -> FakeChannel:
        """Return the single shared fake channel."""
        return self._channel

    def getNumberOfChannels(self) -> int:
        """Return the configured number of channels."""
        return self._n

    def ChannelData(self, index: int) -> FakeChannelData:
        """Return channel data exposing channel_cap for ``index``."""
        return FakeChannelData(self.channel_caps[index])


def patch_canlib(
    monkeypatch: pytest.MonkeyPatch,
    fake: FakeCanlib,
    module: str = "flowgames.actuation.myactuator.hw.actuator",
) -> FakeCanlib:
    """Patch a CAN driver's canlib refs to ``fake``.

    Replaces the driver's canlib module, Frame class, and bitrate lookup so
    construction and bus scans run entirely against the fake channel.
    ``module`` names the driver module; it defaults to MyActuator's.
    """
    monkeypatch.setattr(f"{module}._canlib_module", fake)
    monkeypatch.setattr(f"{module}._Frame", FakeFrame)
    monkeypatch.setattr(f"{module}.to_canlib_bitrate", lambda _: -1)
    return fake

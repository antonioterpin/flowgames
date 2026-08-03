"""Runtime tests for MyActuator with a fake CAN bus.

Covers command routing & exact payloads, the background RX thread,
staleness-aware feedback, malformed-frame handling, real-vs-timeout
read errors, lifecycle/close, and discovery.

The fake canlib here exposes a *real* ``CanNoMsg`` exception class (not a
generic ``Exception``) so the actuator's "only a timeout is benign"
contract is actually exercised.
"""

import math
import queue
import struct
import threading
import time
from collections.abc import Callable, Generator
from typing import Any
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest

from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.hw.myactuator.protocol import (
    MyActuatorSpeedCommand,
    rx_id,
    tx_id,
)

# canlib ChannelCap.VIRTUAL, read from ChannelData.channel_cap.
_VIRTUAL_CAP = 0x00010000
# canlib MessageFlag.ERROR_FRAME, carried on Frame.flags for bus-error frames.
_ERROR_FRAME = 0x20


class FakeCanNoMsg(Exception):
    """Stand-in for canlib.canlib.CanNoMsg (the read-timeout signal)."""


class FakeFrame:
    """Minimal canlib.Frame: stores the fields the actuator/RX read."""

    def __init__(
        self,
        id_: int = 0,
        data: Any = b"",
        dlc: int = 0,
        flags: int = 0,
        **_: Any,
    ) -> None:
        """Store the frame's arbitration id, payload, dlc, and flags."""
        self.id = id_
        self.data = data
        self.dlc = dlc
        self.flags = flags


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
    def setBusParams(self, *_: Any, **__: Any) -> None:  # noqa: N802
        """No-op (bus params are irrelevant to the fake)."""

    def busOn(self) -> None:  # noqa: N802
        """Mark the channel as bus-on."""
        self.bus_on = True

    def busOff(self) -> None:  # noqa: N802
        """Record a bus-off and mark the channel bus-off."""
        self.bus_off_calls += 1
        self.bus_on = False

    def close(self) -> None:
        """Record a channel close."""
        self.close_calls += 1

    def write(self, frame: FakeFrame) -> None:
        """Append a written frame to the write log."""
        self.writes.append(frame)

    def writeSync(self, *_: Any, **__: Any) -> None:  # noqa: N802
        """No-op TX flush."""

    def readStatus(self) -> int:  # noqa: N802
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
            raise FakeCanNoMsg() from None
        with self._rx_activity:
            self._frame_marks.append(self._reads_started)
            self._rx_activity.notify_all()
        return frame

    # --- test helpers ---
    def push(self, frame: FakeFrame) -> None:
        """Enqueue a frame for the RX thread to read."""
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

    CanNoMsg = FakeCanNoMsg

    def __init__(self, channel: FakeChannel, n_channels: int = 2) -> None:
        """Wire the fake module to a single shared channel."""
        self._channel = channel
        self._n = n_channels
        self.channel_caps: list[int] = [0] * n_channels

    def openChannel(self, *_: Any, **__: Any) -> FakeChannel:  # noqa: N802
        """Return the single shared fake channel."""
        return self._channel

    def getNumberOfChannels(self) -> int:  # noqa: N802
        """Return the configured number of channels."""
        return self._n

    def ChannelData(self, index: int) -> FakeChannelData:  # noqa: N802
        """Return channel data exposing channel_cap for ``index``."""
        return FakeChannelData(self.channel_caps[index])


@pytest.fixture
def fake_ch() -> FakeChannel:
    """A fresh fake CAN channel."""
    return FakeChannel()


@pytest.fixture
def fake_canlib(fake_ch: FakeChannel) -> FakeCanlib:
    """A fake canlib module wired to the fake channel."""
    return FakeCanlib(fake_ch)


@pytest.fixture
def patched_canlib(
    monkeypatch: pytest.MonkeyPatch, fake_canlib: FakeCanlib
) -> FakeCanlib:
    """Patch canlib refs so no Kvaser driver is required."""
    monkeypatch.setattr(
        "flowgames.actuation.hw.myactuator.actuator._canlib_module",
        fake_canlib,
    )
    monkeypatch.setattr(
        "flowgames.actuation.hw.myactuator.actuator._Frame", FakeFrame
    )
    monkeypatch.setattr(
        "flowgames.actuation.hw.myactuator.actuator.to_canlib_bitrate",
        lambda _: -1,
    )
    return fake_canlib


def _make_config(
    motor_ids: tuple[int, ...] = (1,),
    max_actuation_speed: float | tuple[float, ...] = 60.0,
    **kwargs: Any,
) -> ActuatorConfigMyActuator:
    return ActuatorConfigMyActuator(
        name="myactuator",
        actuator_model="MyActuator",
        motor_ids=motor_ids,
        max_actuation_speed=max_actuation_speed,
        read_timeout_ms=10,
        inter_frame_delay_s=0.0,
        **kwargs,
    )


def _a2_reply(
    speed_dps: int, temp_c: int = 30, iq_raw: int = 0, angle: int = 0
) -> bytes:
    return bytes(
        [0xA2, temp_c & 0xFF]
        + list(struct.pack("<h", iq_raw))
        + list(struct.pack("<h", speed_dps))
        + list(struct.pack("<H", angle))
    )


def _feed(ch: FakeChannel, motor_id: int, speed_dps: int, **kw: Any) -> None:
    ch.push(
        FakeFrame(id_=rx_id(motor_id), data=_a2_reply(speed_dps, **kw), dlc=8)
    )


def _wait_feedback(actuator: Any, index: int, timeout: float = 2.0) -> float:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        val = actuator.get_feedback()[index]
        if not math.isnan(val):
            return float(val)
        time.sleep(0.005)
    raise AssertionError(f"feedback[{index}] still NaN after {timeout}s")


@pytest.fixture
def make_actuator(
    patched_canlib: FakeCanlib,
) -> Generator[Callable[..., Any], None, None]:
    """Factory building actuators on the fake bus, closed in teardown.

    Depending on ``patched_canlib`` guarantees construction hits the fake
    channel, and every actuator built through the factory is closed even
    when the test body fails, so no RX thread outlives its test.
    """
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    created: list[Any] = []

    def _make(**cfg_kw: Any) -> Any:
        act = ActuatorMyActuator(_make_config(**cfg_kw))
        created.append(act)
        return act

    yield _make
    for act in created:
        act.close()


# --------------------------------------------------------------------- #
# Construction & command routing
# --------------------------------------------------------------------- #
def test_actuator_opens_can_channel_on_init(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Construction opens the CAN channel and goes bus-on."""
    make_actuator()
    assert fake_ch.bus_on is True


def test_actuator_sends_one_frame_per_motor(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """A command addressing two motors transmits one frame each."""
    act = make_actuator(motor_ids=(1, 2))
    act.apply({1: 0.5, 2: -0.3})
    assert len(fake_ch.writes) == 2


def test_actuator_subset_command_leaves_others_untouched(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Addressing a subset emits frames only for the keyed motors."""
    act = make_actuator(motor_ids=(1, 2))
    act.apply({1: 0.5})
    assert len(fake_ch.writes) == 1


def test_actuator_unconfigured_ids_produce_no_frames(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Motor IDs not in motor_ids are ignored, not sent."""
    act = make_actuator(motor_ids=(1, 2))
    act.apply({99: 0.5})
    assert len(fake_ch.writes) == 0


@pytest.mark.parametrize(
    "motor_ids,command,expected_motors",
    [
        # Positional {0: v} with one motor -> that motor's CAN ID.
        ((32,), {0: 0.5}, (32,)),
        # Full positional command -> one frame per configured motor.
        ((30, 31, 32), {0: 0.1, 1: 0.2, 2: 0.3}, (30, 31, 32)),
        # Positional subset: key 2 is not a configured ID -> index 2.
        ((30, 31, 32), {2: 0.5}, (32,)),
        # Motor-ID-keyed subset: 32 is a configured ID -> passes through.
        ((30, 31, 32), {32: 0.5}, (32,)),
        # Mixed-looking keys where 0 is invalid as an ID -> all positional.
        ((30, 31, 32, 1), {0: 1.0, 1: -1.0, 2: 1.0, 3: 0.5}, (30, 31, 32, 1)),
    ],
)
def test_actuator_positional_remap(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    motor_ids: tuple[int, ...],
    command: dict[int, float],
    expected_motors: tuple[int, ...],
) -> None:
    """Positional keys remap to the RIGHT CAN IDs; motor-ID keys pass through.

    Asserting the exact TX arbitration ids (not just the frame count)
    catches a remap that addresses the wrong motor.
    """
    act = make_actuator(motor_ids=motor_ids)
    act.apply(command)
    expected_tx_ids = {tx_id(mid) for mid in expected_motors}
    assert {f.id for f in fake_ch.writes} == expected_tx_ids, (
        f"Command {command} with motor_ids={motor_ids} must address "
        f"exactly the CAN ids {sorted(expected_tx_ids)}, got "
        f"{sorted(f.id for f in fake_ch.writes)}."
    )
    assert len(fake_ch.writes) == len(expected_motors), (
        "Exactly one frame per addressed motor must be written, got "
        f"{len(fake_ch.writes)} frames for {len(expected_motors)} motors."
    )


def test_remap_subset_with_valid_id_is_motor_keyed_by_documented_rule(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Pin the documented (ambiguous) remap rule.

    With motor_ids=(1, 2, 30) the subset command {1: v} is interpreted
    as motor-ID 1 (every key is a valid motor ID), NOT positional index
    1 (which would be motor 2). This asserts the fixed, documented
    behaviour so a future change to the heuristic is caught.
    """
    act = make_actuator(motor_ids=(1, 2, 30))
    act.apply({1: 1.0})
    assert len(fake_ch.writes) == 1
    # tx_id(1) == 0x141; motor 2 (positional) would be 0x142.
    assert fake_ch.writes[0].id == 0x141


def test_actuator_per_motor_scaling_exact_payload(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Each motor scales by its own max RPM; assert exact wire bytes.

    {1: 1.0, 2: 1.0} with max (100, 200) RPM must encode 600 and 1200
    deg/s -- verified at the byte level, not just by frame count.
    """
    act = make_actuator(motor_ids=(1, 2), max_actuation_speed=(100.0, 200.0))
    act.apply({1: 1.0, 2: 1.0})
    assert len(fake_ch.writes) == 2
    by_id = {f.id: bytes(f.data) for f in fake_ch.writes}
    assert by_id[tx_id(1)] == bytes(
        MyActuatorSpeedCommand(motor_id=1, speed_dps=100.0 * 6.0).to_bytes()
    )
    assert by_id[tx_id(2)] == bytes(
        MyActuatorSpeedCommand(motor_id=2, speed_dps=200.0 * 6.0).to_bytes()
    )


# --------------------------------------------------------------------- #
# Feedback (background RX thread)
# --------------------------------------------------------------------- #
def test_feedback_is_nan_before_first_reply(
    make_actuator: Callable[..., Any],
) -> None:
    """A motor that has never replied reports NaN, not a fake 0.0.

    0.0 is indistinguishable from "stopped"; NaN tells the controller
    the motor has not been heard from.
    """
    act = make_actuator(motor_ids=(1, 2))
    fb = act.get_feedback()
    assert fb.shape == (2,)
    assert np.all(np.isnan(fb))


def test_feedback_reported_in_rpm_via_rx_thread(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """The RX thread decodes a reply; speed is converted deg/s -> RPM."""
    act = make_actuator(motor_ids=(1,))
    _feed(fake_ch, motor_id=1, speed_dps=90)
    assert _wait_feedback(act, 0) == pytest.approx(90 / 6.0)


# Staleness window configured for the staleness test, and a clock jump
# strictly past it. Staleness is a pure function of (now - last_reply_ts),
# so jumping the clock replaces a real sleep deterministically.
_STALE_WINDOW_S = 0.05
_PAST_STALE_JUMP_S = 3 * _STALE_WINDOW_S


def test_feedback_goes_stale_to_nan(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feedback older than feedback_stale_after_s becomes NaN again.

    After motors stop replying (cable yanked / bus-off) the actuator
    must not keep reporting the last good value forever. The clock the
    actuator reads is advanced past the window instead of sleeping, so
    the outcome does not depend on scheduler timing.
    """
    act = make_actuator(motor_ids=(1,), feedback_stale_after_s=_STALE_WINDOW_S)
    _feed(fake_ch, motor_id=1, speed_dps=60)
    assert _wait_feedback(act, 0) == pytest.approx(
        10.0
    ), "A fresh reply must be reported before it can go stale."
    # The reply timestamp was taken at or before this instant, so the
    # frozen clock is >= last_reply_ts + jump > staleness window.
    frozen_now = time.perf_counter() + _PAST_STALE_JUMP_S
    monkeypatch.setattr(
        "flowgames.actuation.hw.myactuator.actuator.time.perf_counter",
        lambda: frozen_now,
    )
    assert math.isnan(
        act.get_feedback()[0]
    ), "Feedback older than the staleness window must be reported as NaN."


@pytest.mark.parametrize(
    "frame",
    [
        FakeFrame(id_=rx_id(1), data=bytes([0xA2] + [0] * 7), dlc=4),  # dlc!=8
        FakeFrame(id_=rx_id(1), data=bytes([0x00] + [0] * 7), dlc=8),  # cmd!=A2
        FakeFrame(id_=rx_id(1), data=bytes([0xA2, 0, 0]), dlc=8),  # short
        FakeFrame(
            id_=rx_id(9), data=bytes([0xA2] + [0] * 7), dlc=8
        ),  # other id
    ],
)
def test_malformed_frames_are_ignored(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel, frame: FakeFrame
) -> None:
    """Malformed frames never corrupt feedback; the motor stays NaN.

    Covers dlc!=8, wrong command byte, short payload, and foreign ID.
    Waits until the RX thread has fully handled the frame, so NaN here
    proves "deliberately rejected", not "not yet processed".
    """
    act = make_actuator(motor_ids=(1,))
    fake_ch.push(frame)
    fake_ch.wait_frames_handled(1)
    assert math.isnan(
        act.get_feedback()[0]
    ), "A malformed frame must be ignored: feedback must stay NaN."


def test_real_read_error_does_not_kill_rx_or_corrupt_feedback(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """A non-CanNoMsg read error is not mistaken for a timeout/frame.

    The RX loop survives a genuine bus error (logs + backs off) and a
    subsequent valid reply is still decoded -- it does not busy-loop or
    die, and the error is not treated as feedback.
    """
    act = make_actuator(motor_ids=(1,))
    fake_ch.raise_once(RuntimeError("canERR_HARDWARE"))
    fake_ch.wait_errors_handled(1)
    assert math.isnan(
        act.get_feedback()[0]
    ), "A read error must never be decoded as motor feedback."
    _feed(fake_ch, motor_id=1, speed_dps=120)
    assert _wait_feedback(act, 0) == pytest.approx(
        20.0
    ), "The RX loop must survive a read error and decode later replies."


# --------------------------------------------------------------------- #
# wait=True
# --------------------------------------------------------------------- #
# Generous staleness window so the pre-fed reply cannot expire between
# being decoded and apply(wait=True) polling it, even on a loaded box.
_NO_STALE_WINDOW_S = 60.0
# Short wait bound for the timeout test: long enough to be a real wait,
# short enough to keep the test fast.
_SHORT_WAIT_TIMEOUT_S = 0.1


def test_wait_true_returns_when_feedback_reaches_setpoint(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apply(wait=True) returns because feedback reached the setpoint.

    The matching reply is decoded BEFORE the wait starts polling, so the
    wait must exit on the reached condition -- proven by the feedback
    state and the absence of the timeout warning, not by wall-clock
    bounds.
    """
    log = _spy_scan_logger(monkeypatch)
    act = make_actuator(
        motor_ids=(1,),
        max_actuation_speed=60.0,
        feedback_stale_after_s=_NO_STALE_WINDOW_S,
    )

    # Setpoint 0.5 -> 30 RPM -> 180 deg/s; make the matching reply
    # visible in feedback before wait starts polling.
    _feed(fake_ch, motor_id=1, speed_dps=180)
    assert _wait_feedback(act, 0) == pytest.approx(
        30.0
    ), "The pre-fed reply must be decoded before apply(wait=True) runs."

    act.apply({1: 0.5}, wait=True)

    assert act.get_feedback()[0] == pytest.approx(
        30.0
    ), "After wait=True returns, feedback must equal the setpoint speed."
    warnings = " ".join(str(c[0][0]) for c in log.warning.call_args_list)
    assert "timed out" not in warnings, (
        "wait=True must return via the reached condition, not by "
        f"hitting the timeout; warnings: {warnings!r}"
    )


def test_wait_true_times_out_without_raising(
    make_actuator: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A motor that never reports does not wedge the loop forever.

    wait=True is bounded by wait_timeout_s and logs instead of raising:
    the call returns, feedback is still NaN, and the timeout warning is
    the observable outcome (no elapsed-time window needed).
    """
    log = _spy_scan_logger(monkeypatch)
    act = make_actuator(motor_ids=(1,), wait_timeout_s=_SHORT_WAIT_TIMEOUT_S)
    act.apply({1: 0.5}, wait=True)  # no replies fed -> stays NaN
    assert math.isnan(
        act.get_feedback()[0]
    ), "With no replies the motor must still be NaN after the wait."
    warnings = " ".join(str(c[0][0]) for c in log.warning.call_args_list)
    assert "timed out" in warnings, (
        "The bounded wait must log its timeout instead of raising; "
        f"warnings: {warnings!r}"
    )


# --------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------- #
def test_close_stops_rx_thread_and_releases_channel(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """close() joins the RX thread and busOff+close the channel."""
    act = make_actuator(motor_ids=(1,))
    rx_thread = act._rx_thread
    act.close()
    assert not rx_thread.is_alive()
    assert fake_ch.bus_off_calls >= 1
    assert fake_ch.close_calls >= 1


def test_close_is_idempotent(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Calling close() twice does not double-close the channel."""
    act = make_actuator(motor_ids=(1,))
    act.close()
    after_first = fake_ch.close_calls
    act.close()
    assert fake_ch.close_calls == after_first


def test_context_manager_closes(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """The actuator is usable as a context manager."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    with ActuatorMyActuator(_make_config(motor_ids=(1,))) as act:
        assert act._rx_thread.is_alive()
    assert fake_ch.close_calls >= 1


# --------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------- #
def test_detect_port_deprioritizes_virtual_channels(
    patched_canlib: FakeCanlib,
) -> None:
    """Virtual Kvaser channels are returned after physical ones.

    So a caller picking ports[0] prefers a real interface. Channel
    indices are reported as strings (the launcher's port contract).
    """
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    # Channel 0 virtual, channel 1 physical -> physical must come first. The
    # virtual marker lives in channel_cap; channel_flags is 0 on a closed
    # channel, so reading flags would (wrongly) call every channel physical.
    patched_canlib.channel_caps = [_VIRTUAL_CAP, 0]
    ports = ActuatorMyActuator.detect_port()
    assert ports and all(
        isinstance(p, str) for p in ports
    ), f"detect_port must return channel indices as strings, got {ports!r}."
    assert ports[0] == "1", "The physical channel must be listed first."
    assert ports[-1] == "0", "The virtual channel must be listed last."


# --------------------------------------------------------------------- #
# Bus scan (motor auto-detection)
# --------------------------------------------------------------------- #
class FakeScanChannel(FakeChannel):
    """Fake channel that answers scan probes the way real motors do.

    ``write`` decodes the probe's tx id and, for a *present* motor, enqueues
    an A2 reply once that motor has been probed ``reply_after`` times -- a
    model of firmware that ignores the first frame(s) after bus-on, which is
    the exact failure mode the old single-shot scan tripped over. Ids in
    ``error_ids`` instead emit a reply-shaped frame carrying the ERROR_FRAME
    flag, so the scan's error-frame filtering is exercised.
    """

    def __init__(
        self,
        present_ids: set[int],
        reply_after: int = 1,
        error_ids: tuple[int, ...] = (),
    ) -> None:
        """Configure which ids reply, after how many probes, and which error."""
        super().__init__()
        self._present = set(present_ids)
        self._reply_after = reply_after
        self._error_ids = set(error_ids)
        self._probe_counts: dict[int, int] = {}

    def write(self, frame: FakeFrame) -> None:
        """Log the probe and enqueue a (real or error) reply when due."""
        super().write(frame)
        mid = frame.id - 0x140  # tx_id(mid) == 0x140 + mid
        if mid in self._error_ids:
            self.push(
                FakeFrame(
                    id_=rx_id(mid), data=_a2_reply(0), dlc=8, flags=_ERROR_FRAME
                )
            )
        if mid in self._present:
            self._probe_counts[mid] = self._probe_counts.get(mid, 0) + 1
            if self._probe_counts[mid] >= self._reply_after:
                self.push(FakeFrame(id_=rx_id(mid), data=_a2_reply(0), dlc=8))


def _patch_scan(
    monkeypatch: pytest.MonkeyPatch, channel: FakeChannel
) -> FakeCanlib:
    """Patch the driver's canlib refs to a fake wired to ``channel``."""
    fake = FakeCanlib(channel)
    monkeypatch.setattr(
        "flowgames.actuation.hw.myactuator.actuator._canlib_module", fake
    )
    monkeypatch.setattr(
        "flowgames.actuation.hw.myactuator.actuator._Frame", FakeFrame
    )
    monkeypatch.setattr(
        "flowgames.actuation.hw.myactuator.actuator.to_canlib_bitrate",
        lambda _: -1,
    )
    return fake


def _scan(channel: FakeChannel, monkeypatch: pytest.MonkeyPatch, **kw: Any):
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    _patch_scan(monkeypatch, channel)
    kw.setdefault("inter_frame_delay_s", 0.0)
    kw.setdefault("reply_window_ms", 20)
    return ActuatorMyActuator.scan_bus(channel=0, **kw)


def test_scan_bus_detects_only_responding_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Probing 1..32 returns exactly the powered motors, sorted.

    Mirrors the rig where 5, 30, 31, 32 are wired: the scan must surface
    those (incl. the unlisted 5) so the dashboard can drop the configured
    ids that never reply.
    """
    ch = FakeScanChannel(present_ids={5, 30, 31, 32})
    found = _scan(ch, monkeypatch, ids=range(1, 33), rounds=2)
    assert found == [5, 30, 31, 32]


def test_scan_bus_recovers_motor_that_ignores_first_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A motor that answers only the second probe is still detected.

    This is the real-hardware regression: a single command per id was
    unreliable, so the scan returned empty and nothing got dropped.
    """
    ch = FakeScanChannel(present_ids={5}, reply_after=2)
    found = _scan(ch, monkeypatch, ids=[5], rounds=3)
    assert found == [5]


def test_scan_bus_single_round_misses_first_probe_ignorer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One round is not enough for first-probe-ignoring firmware.

    Documents *why* the scan re-probes: with rounds=1 the same motor is
    missed, which is precisely the old behaviour.
    """
    ch = FakeScanChannel(present_ids={5}, reply_after=2)
    found = _scan(ch, monkeypatch, ids=[5], rounds=1)
    assert found == []


def test_scan_bus_filters_error_frames_but_keeps_real_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply-shaped ERROR_FRAME is never counted as a present motor."""
    ch = FakeScanChannel(present_ids={5}, error_ids=(7,))
    found = _scan(ch, monkeypatch, ids=[5, 7], rounds=2)
    assert found == [5]


def test_scan_bus_returns_empty_when_no_motor_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty bus yields an empty list (dashboard then hides the node)."""
    ch = FakeScanChannel(present_ids=set())
    found = _scan(ch, monkeypatch, ids=[1, 2, 3], rounds=2)
    assert found == []


def _spy_scan_logger(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Capture loggers the actuator builds via ``gg.get_logger``.

    ``gg.get_logger`` returns a goggles ``CoreTextLogger``, not a stdlib
    logger, so ``caplog`` cannot see it. Patch BEFORE constructing the
    actuator (or calling ``scan_bus``) so its loggers resolve to the spy.

    Args:
        monkeypatch: Fixture used to swap the goggles logger factory.

    Returns:
        The mock logger the actuator/scan will write to.
    """
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    # Force the instance-logger path onto the gg.get_logger fallback even
    # if an earlier test installed central loggers via flowgames.logging.
    monkeypatch.setattr(
        "flowgames.actuation.actuator.get_loggers", lambda: (None, None)
    )
    return log


def test_scan_bus_real_read_error_is_reported_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A genuine read error is logged, not silently taken for "no reply".

    ``CanNoMsg`` means "nothing on the bus yet"; anything else is a real
    fault. Catching both alike would hide a broken channel behind an empty
    scan result, which is the failure this guards against.
    """
    log = _spy_scan_logger(monkeypatch)
    ch = FakeScanChannel(present_ids={5})
    ch.raise_once(RuntimeError("canERR_HARDWARE"))
    found = _scan(ch, monkeypatch, ids=[5], rounds=2)
    warnings = " ".join(str(c[0][0]) for c in log.warning.call_args_list)
    assert "canERR_HARDWARE" in warnings
    # One bad read must not abort discovery: the motor is still found.
    assert found == [5]


class _ErrorOnReplyScanChannel(FakeScanChannel):
    """Scan channel whose failure lands in the *reply* window, not the drain.

    ``raise_once`` alone is consumed by the pre-scan drain, so it never
    reaches the reply-collection read. Arming the error when the first
    probe is written puts it in the window instead, covering the other
    read site.
    """

    def __init__(self, present_ids: set[int], exc: BaseException) -> None:
        """Store the error to arm once probing starts."""
        super().__init__(present_ids=present_ids)
        self._armed = exc

    def write(self, frame: FakeFrame) -> None:
        """Write the probe, then arm the error for the reply read."""
        super().write(frame)
        if self._armed is not None:
            self.raise_once(self._armed)
            self._armed = None


def test_scan_bus_read_error_in_reply_window_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read fault while collecting replies is surfaced and survivable.

    Covers the reply-window read specifically -- the pre-scan drain is a
    separate read site with its own handler.
    """
    log = _spy_scan_logger(monkeypatch)
    ch = _ErrorOnReplyScanChannel({5}, RuntimeError("canERR_NOMSG_FAKE"))
    found = _scan(ch, monkeypatch, ids=[5], rounds=3)
    warnings = " ".join(str(c[0][0]) for c in log.warning.call_args_list)
    assert "canERR_NOMSG_FAKE" in warnings
    assert found == [5]  # scan continued past the bad read


def test_scan_bus_no_msg_during_scan_is_not_logged_as_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty bus is silent -- CanNoMsg must not be reported as a fault.

    The counterpart to the test above: read timeouts are the normal idle
    signal and would otherwise flood the log on every quiet scan.
    """
    log = _spy_scan_logger(monkeypatch)
    ch = FakeScanChannel(present_ids=set())
    found = _scan(ch, monkeypatch, ids=[1, 2], rounds=2)
    warnings = " ".join(str(c[0][0]) for c in log.warning.call_args_list)
    assert found == []
    assert "read error" not in warnings


def test_scan_bus_returns_empty_when_channel_open_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A channel that cannot be opened returns empty rather than raising."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    fake = _patch_scan(monkeypatch, FakeScanChannel(present_ids={5}))

    def _boom(*_a: Any, **_k: Any) -> FakeChannel:
        raise RuntimeError("channel busy")

    monkeypatch.setattr(fake, "openChannel", _boom)
    assert ActuatorMyActuator.scan_bus(channel=0, ids=[5]) == []


def test_scan_bus_closes_channel_after_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scan releases its own channel (busOff + close) when done."""
    ch = FakeScanChannel(present_ids={5})
    _scan(ch, monkeypatch, ids=[5], rounds=1)
    assert ch.bus_off_calls >= 1
    assert ch.close_calls >= 1


def test_scan_bus_closes_channel_when_bus_on_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial open (bus-on raising) still closes the channel, no leak.

    Kvaser channels are typically exclusive: if openChannel succeeds but
    busOn raises, the handle must be released (else the next scan or an
    actuator construction hits "channel busy"). The scan still returns an
    empty list rather than propagating the error.
    """
    ch = FakeScanChannel(present_ids={5})

    def _boom() -> None:
        raise RuntimeError("bus-on failed")

    monkeypatch.setattr(ch, "busOn", _boom)
    found = _scan(ch, monkeypatch, ids=[5], rounds=1)
    assert found == []
    assert ch.close_calls >= 1


# --------------------------------------------------------------------------- #
# Silent-scan classification: dead bus vs quiet bus
# --------------------------------------------------------------------------- #


class _DeadBusScanChannel(FakeChannel):
    """Fake channel modeling a physically broken bus.

    Writes queue but are never acknowledged (``writeSync`` always times
    out), every TX attempt surfaces a bus-error frame on RX, and the
    controller reports BUS_OFF -- exactly what a shorted / unterminated /
    bitrate-mismatched bus looks like through canlib.
    """

    def __init__(self) -> None:
        """Start with a BUS_OFF controller status."""
        super().__init__()
        self.status = 0x2  # canlib Stat.BUS_OFF

    def write(self, frame: FakeFrame) -> None:
        """Queue the write and emit a bus-error frame, like a faulted bus."""
        super().write(frame)
        self.push(FakeFrame(id_=0, data=b"\x00" * 4, dlc=4, flags=_ERROR_FRAME))

    def writeSync(self, *_: Any, **__: Any) -> None:  # noqa: N802
        """Time out: nothing ever ACKs, so the TX queue never drains."""
        raise RuntimeError("canERR_TIMEOUT")

    def readStatus(self) -> int:  # noqa: N802
        """Report the faulted controller status."""
        return self.status


def test_scan_bus_dead_bus_is_logged_as_wiring_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Probes never ACKed -> ERROR with the physical-layer checklist.

    "Motors are powered" and "the scan heard nothing" can both be true
    when the wiring is broken; without this classification that state is
    indistinguishable from an unpowered bus and gets misdiagnosed.
    """
    log = _spy_scan_logger(monkeypatch)
    found = _scan(_DeadBusScanChannel(), monkeypatch, ids=[1, 2], rounds=2)
    assert found == []
    errors = " ".join(str(c[0][0]) for c in log.error.call_args_list)
    assert "no probe was ever acknowledged" in errors
    assert "termination" in errors


def test_scan_bus_acked_but_silent_is_logged_as_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ACKed probes with zero replies -> WARNING that the bus is alive."""
    log = _spy_scan_logger(monkeypatch)
    found = _scan(FakeScanChannel(present_ids=set()), monkeypatch, ids=[7])
    assert found == []
    warnings = " ".join(str(c[0][0]) for c in log.warning.call_args_list)
    assert "alive" in warnings
    assert not log.error.call_args_list


def test_scan_bus_success_emits_no_bus_diagnosis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan that finds motors logs neither fault nor alive-but-silent."""
    log = _spy_scan_logger(monkeypatch)
    found = _scan(FakeScanChannel(present_ids={5}), monkeypatch, ids=[5])
    assert found == [5]
    assert not log.error.call_args_list


# --------------------------------------------------------------------------- #
# No-channel diagnosis: Kvaser adapter present but unusable by canlib
# --------------------------------------------------------------------------- #


def _fake_sysfs(tmp_path: Any, driver: str | None) -> str:
    """Build a sysfs skeleton with one Kvaser interface bound to ``driver``."""
    root = tmp_path / "usb"
    dev = root / "1-12.2"
    iface = dev / "1-12.2:1.0"
    iface.mkdir(parents=True)
    (dev / "idVendor").write_text("0bfd\n")
    if driver is not None:
        target = tmp_path / "drivers" / driver
        target.mkdir(parents=True)
        (iface / "driver").symlink_to(target)
    return str(root)


def test_diagnose_reports_socketcan_conflict(tmp_path: Any) -> None:
    """The in-kernel driver claiming the adapter names the fix script."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    msg = ActuatorMyActuator.diagnose_missing_channels(
        _fake_sysfs(tmp_path, "kvaser_usb")
    )
    assert msg is not None
    assert "kvaser_usb" in msg
    assert "fix-kvaser-driver.sh" in msg


def test_diagnose_reports_unbound_adapter(tmp_path: Any) -> None:
    """An adapter with no driver bound points at linuxcan + the script."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    msg = ActuatorMyActuator.diagnose_missing_channels(
        _fake_sysfs(tmp_path, None)
    )
    assert msg is not None
    assert "no USB driver" in msg
    assert "fix-kvaser-driver.sh" in msg


def test_diagnose_linuxcan_bound_reports_version_skew(tmp_path: Any) -> None:
    """Bound to mhydra yet zero channels -> canlib/linuxcan skew message."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    msg = ActuatorMyActuator.diagnose_missing_channels(
        _fake_sysfs(tmp_path, "mhydra")
    )
    assert msg is not None
    assert "mhydra" in msg
    assert "linuxcan" in msg


def test_diagnose_none_without_kvaser_hardware(tmp_path: Any) -> None:
    """No Kvaser on USB: zero channels is the truth, nothing to explain."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    root = tmp_path / "usb"
    root.mkdir()
    assert ActuatorMyActuator.diagnose_missing_channels(str(root)) is None


def test_diagnose_reports_missing_canlib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A missing canlib package is its own actionable message."""
    import flowgames.actuation.hw.myactuator.actuator as m

    monkeypatch.setattr(m, "_canlib_module", None)
    msg = m.ActuatorMyActuator.diagnose_missing_channels(str(tmp_path))
    assert msg is not None
    assert "canlib" in msg


def test_detect_port_zero_channels_logs_diagnosis_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_port with zero channels ERROR-logs the diagnosis, only once."""
    import flowgames.actuation.hw.myactuator.actuator as m

    log = _spy_scan_logger(monkeypatch)
    monkeypatch.setattr(
        m, "_canlib_module", FakeCanlib(FakeChannel(), n_channels=0)
    )
    monkeypatch.setattr(m, "_no_channel_diagnosis_logged", False)
    monkeypatch.setattr(
        m.ActuatorMyActuator,
        "diagnose_missing_channels",
        staticmethod(lambda sysfs_usb_root="": "adapter stolen -- run it"),
    )
    assert m.ActuatorMyActuator.detect_port() == []
    assert m.ActuatorMyActuator.detect_port() == []
    assert log.error.call_count == 1
    assert "adapter stolen" in str(log.error.call_args_list[0][0][0])

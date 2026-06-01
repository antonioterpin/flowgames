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
import time
from typing import Any

import numpy as np
import pytest

from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.hw.myactuator.protocol import (
    MyActuatorSpeedCommand,
    rx_id,
)

_VIRTUAL_FLAG = 0x00010000


class FakeCanNoMsg(Exception):
    """Stand-in for canlib.canlib.CanNoMsg (the read-timeout signal)."""


class FakeFrame:
    """Minimal canlib.Frame: stores the fields the actuator/RX read."""

    def __init__(
        self, id_: int = 0, data: Any = b"", dlc: int = 0, **_: Any
    ) -> None:
        """Store the frame's arbitration id, payload, and dlc."""
        self.id = id_
        self.data = data
        self.dlc = dlc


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

    # --- RX ---
    def read(self, timeout: int = 0) -> FakeFrame:
        """Return a queued frame, a pending error, or raise CanNoMsg."""
        if self._read_error is not None:
            err, self._read_error = self._read_error, None
            raise err
        try:
            return self._rx.get(timeout=max(timeout, 1) / 1000.0)
        except queue.Empty:
            raise FakeCanNoMsg() from None

    # --- test helpers ---
    def push(self, frame: FakeFrame) -> None:
        """Enqueue a frame for the RX thread to read."""
        self._rx.put(frame)

    def raise_once(self, exc: BaseException) -> None:
        """Make the next read() raise ``exc`` once."""
        self._read_error = exc


class FakeChannelData:
    """canlib.ChannelData stand-in exposing channel_flags."""

    def __init__(self, flags: int) -> None:
        """Store the channel capability flags bitmask."""
        self.channel_flags = flags


class FakeCanlib:
    """canlib module stand-in returning a single shared channel."""

    CanNoMsg = FakeCanNoMsg

    def __init__(self, channel: FakeChannel, n_channels: int = 2) -> None:
        """Wire the fake module to a single shared channel."""
        self._channel = channel
        self._n = n_channels
        self.channel_flags: list[int] = [0] * n_channels

    def openChannel(self, *_: Any, **__: Any) -> FakeChannel:  # noqa: N802
        """Return the single shared fake channel."""
        return self._channel

    def getNumberOfChannels(self) -> int:  # noqa: N802
        """Return the configured number of channels."""
        return self._n

    def ChannelData(self, index: int) -> FakeChannelData:  # noqa: N802
        """Return channel data exposing channel_flags for ``index``."""
        return FakeChannelData(self.channel_flags[index])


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


def _new(patched_canlib: FakeCanlib, **cfg_kw: Any) -> Any:
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    return ActuatorMyActuator(_make_config(**cfg_kw))


# --------------------------------------------------------------------- #
# Construction & command routing
# --------------------------------------------------------------------- #
def test_actuator_opens_can_channel_on_init(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """Construction opens the CAN channel and goes bus-on."""
    act = _new(patched_canlib)
    assert fake_ch.bus_on is True
    act.close()


def test_actuator_sends_one_frame_per_motor(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """A command addressing two motors transmits one frame each."""
    act = _new(patched_canlib, motor_ids=(1, 2))
    act.apply({1: 0.5, 2: -0.3})
    assert len(fake_ch.writes) == 2
    act.close()


def test_actuator_subset_command_leaves_others_untouched(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """Addressing a subset emits frames only for the keyed motors."""
    act = _new(patched_canlib, motor_ids=(1, 2))
    act.apply({1: 0.5})
    assert len(fake_ch.writes) == 1
    act.close()


def test_actuator_unconfigured_ids_produce_no_frames(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """Motor IDs not in motor_ids are ignored, not sent."""
    act = _new(patched_canlib, motor_ids=(1, 2))
    act.apply({99: 0.5})
    assert len(fake_ch.writes) == 0
    act.close()


def test_actuator_rejects_command_outside_normalised_range(
    patched_canlib: FakeCanlib,
) -> None:
    """Commands outside [-1, 1] are rejected before reaching hardware."""
    act = _new(patched_canlib)
    with pytest.raises(ValueError):
        act.apply({1: 1.5})
    with pytest.raises(ValueError):
        act.apply({1: -1.1})
    act.close()


@pytest.mark.parametrize(
    "motor_ids,command,expected_frames",
    [
        ((32,), {0: 0.5}, 1),
        ((30, 31, 32), {0: 0.1, 1: 0.2, 2: 0.3}, 3),
        ((30, 31, 32), {2: 0.5}, 1),
        ((30, 31, 32), {32: 0.5}, 1),
        ((30, 31, 32, 1), {0: 1.0, 1: -1.0, 2: 1.0, 3: 0.5}, 4),
    ],
)
def test_actuator_positional_remap(
    patched_canlib: FakeCanlib,
    fake_ch: FakeChannel,
    motor_ids: tuple[int, ...],
    command: dict[int, float],
    expected_frames: int,
) -> None:
    """Positional keys remap to CAN IDs; motor-ID keys pass through."""
    act = _new(patched_canlib, motor_ids=motor_ids)
    act.apply(command)
    assert len(fake_ch.writes) == expected_frames
    act.close()


def test_remap_subset_with_valid_id_is_motor_keyed_by_documented_rule(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """Pin the documented (ambiguous) remap rule.

    With motor_ids=(1, 2, 30) the subset command {1: v} is interpreted
    as motor-ID 1 (every key is a valid motor ID), NOT positional index
    1 (which would be motor 2). This asserts the fixed, documented
    behaviour so a future change to the heuristic is caught.
    """
    act = _new(patched_canlib, motor_ids=(1, 2, 30))
    act.apply({1: 1.0})
    assert len(fake_ch.writes) == 1
    # tx_id(1) == 0x141; motor 2 (positional) would be 0x142.
    assert fake_ch.writes[0].id == 0x141
    act.close()


def test_actuator_per_motor_scaling_exact_payload(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """Each motor scales by its own max RPM; assert exact wire bytes.

    {1: 1.0, 2: 1.0} with max (100, 200) RPM must encode 600 and 1200
    deg/s -- verified at the byte level, not just by frame count.
    """
    act = _new(
        patched_canlib, motor_ids=(1, 2), max_actuation_speed=(100.0, 200.0)
    )
    act.apply({1: 1.0, 2: 1.0})
    assert len(fake_ch.writes) == 2
    by_id = {f.id: bytes(f.data) for f in fake_ch.writes}
    from flowgames.actuation.hw.myactuator.protocol import tx_id

    assert by_id[tx_id(1)] == bytes(
        MyActuatorSpeedCommand(motor_id=1, speed_dps=100.0 * 6.0).to_bytes()
    )
    assert by_id[tx_id(2)] == bytes(
        MyActuatorSpeedCommand(motor_id=2, speed_dps=200.0 * 6.0).to_bytes()
    )
    act.close()


# --------------------------------------------------------------------- #
# Feedback (background RX thread)
# --------------------------------------------------------------------- #
def test_feedback_is_nan_before_first_reply(
    patched_canlib: FakeCanlib,
) -> None:
    """A motor that has never replied reports NaN, not a fake 0.0.

    0.0 is indistinguishable from "stopped"; NaN tells the controller
    the motor has not been heard from.
    """
    act = _new(patched_canlib, motor_ids=(1, 2))
    fb = act.get_feedback()
    assert fb.shape == (2,)
    assert np.all(np.isnan(fb))
    act.close()


def test_feedback_reported_in_rpm_via_rx_thread(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """The RX thread decodes a reply; speed is converted deg/s -> RPM."""
    act = _new(patched_canlib, motor_ids=(1,))
    _feed(fake_ch, motor_id=1, speed_dps=90)
    assert _wait_feedback(act, 0) == pytest.approx(90 / 6.0)
    act.close()


def test_feedback_goes_stale_to_nan(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """Feedback older than feedback_stale_after_s becomes NaN again.

    After motors stop replying (cable yanked / bus-off) the actuator
    must not keep reporting the last good value forever.
    """
    act = _new(patched_canlib, motor_ids=(1,), feedback_stale_after_s=0.05)
    _feed(fake_ch, motor_id=1, speed_dps=60)
    assert _wait_feedback(act, 0) == pytest.approx(10.0)
    time.sleep(0.12)  # exceed the staleness window with no new replies
    assert math.isnan(act.get_feedback()[0])
    act.close()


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
    patched_canlib: FakeCanlib, fake_ch: FakeChannel, frame: FakeFrame
) -> None:
    """Malformed frames never corrupt feedback; the motor stays NaN.

    Covers dlc!=8, wrong command byte, short payload, and foreign ID.
    """
    act = _new(patched_canlib, motor_ids=(1,))
    fake_ch.push(frame)
    time.sleep(0.05)
    assert math.isnan(act.get_feedback()[0])
    act.close()


def test_real_read_error_does_not_kill_rx_or_corrupt_feedback(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """A non-CanNoMsg read error is not mistaken for a timeout/frame.

    The RX loop survives a genuine bus error (logs + backs off) and a
    subsequent valid reply is still decoded -- it does not busy-loop or
    die, and the error is not treated as feedback.
    """
    act = _new(patched_canlib, motor_ids=(1,))
    fake_ch.raise_once(RuntimeError("canERR_HARDWARE"))
    time.sleep(0.08)
    assert math.isnan(act.get_feedback()[0])  # error != feedback
    _feed(fake_ch, motor_id=1, speed_dps=120)
    assert _wait_feedback(act, 0) == pytest.approx(20.0)  # loop survived
    act.close()


# --------------------------------------------------------------------- #
# wait=True
# --------------------------------------------------------------------- #
def test_wait_true_returns_when_feedback_reaches_setpoint(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """apply(wait=True) blocks until measured speed ~ setpoint."""
    act = _new(patched_canlib, motor_ids=(1,), max_actuation_speed=60.0)

    # Setpoint 0.5 -> 30 RPM -> 180 deg/s; pre-load a matching reply so
    # the RX thread reports it as soon as wait starts polling.
    for _ in range(50):
        _feed(fake_ch, motor_id=1, speed_dps=180)
    t0 = time.perf_counter()
    act.apply({1: 0.5}, wait=True)
    assert time.perf_counter() - t0 < 1.5
    act.close()


def test_wait_true_times_out_without_raising(
    patched_canlib: FakeCanlib,
) -> None:
    """A motor that never reports does not wedge the loop forever.

    wait=True is bounded by wait_timeout_s and logs instead of raising.
    """
    act = _new(patched_canlib, motor_ids=(1,), wait_timeout_s=0.1)
    t0 = time.perf_counter()
    act.apply({1: 0.5}, wait=True)  # no replies fed -> stays NaN
    elapsed = time.perf_counter() - t0
    assert 0.1 <= elapsed < 1.0
    act.close()


# --------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------- #
def test_close_stops_rx_thread_and_releases_channel(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """close() joins the RX thread and busOff+close the channel."""
    act = _new(patched_canlib, motor_ids=(1,))
    rx_thread = act._rx_thread
    act.close()
    assert not rx_thread.is_alive()
    assert fake_ch.bus_off_calls >= 1
    assert fake_ch.close_calls >= 1


def test_close_is_idempotent(
    patched_canlib: FakeCanlib, fake_ch: FakeChannel
) -> None:
    """Calling close() twice does not double-close the channel."""
    act = _new(patched_canlib, motor_ids=(1,))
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


def test_no_del_attribute() -> None:
    """__del__ is intentionally removed (unreliable at interpreter exit)."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    assert "__del__" not in ActuatorMyActuator.__dict__


# --------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------- #
def test_detect_port_returns_channel_strings(
    patched_canlib: FakeCanlib,
) -> None:
    """detect_port() returns channel indices as strings."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    ports = ActuatorMyActuator.detect_port()
    assert ports and all(isinstance(p, str) for p in ports)


def test_detect_port_deprioritizes_virtual_channels(
    patched_canlib: FakeCanlib,
) -> None:
    """Virtual Kvaser channels are returned after physical ones.

    So a caller picking ports[0] prefers a real interface.
    """
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    # Channel 0 virtual, channel 1 physical -> physical must come first.
    patched_canlib.channel_flags = [_VIRTUAL_FLAG, 0]
    ports = ActuatorMyActuator.detect_port()
    assert ports[0] == "1"
    assert ports[-1] == "0"

"""Runtime tests for a single MyActuator on a fake CAN bus.

Covers command routing & exact payloads, the background RX thread,
staleness-aware feedback, malformed-frame handling, real-vs-timeout read
errors, lifecycle/close, the run lock that keeps operator tools off the
channel while the motors are driven, and the watchdog that stops the run
when another sender commands its motors. Bus-wide motor discovery lives in
``test_myactuator_scan_bus.py`` and channel discovery in
``test_myactuator_discovery.py``.

The fake canlib stack (``tests/support/fake_canlib.py``) exposes a *real*
``CanNoMsg`` exception class (not a generic ``Exception``) so the
actuator's "only a timeout is benign" contract is actually exercised.
"""

import math
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.hw.myactuator.protocol import (
    CANID_CONFIG_ARB_ID,
    MyActuatorSetIdCommand,
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    rx_id,
    tx_id,
)
from flowgames.can import CanBusBusyError, CanBusLock
from tests.support.fake_canlib import (
    FakeCanlib,
    FakeChannel,
    FakeFrame,
    a2_reply,
)


def _feed(ch: FakeChannel, motor_id: int, speed_dps: int, **kw: Any) -> None:
    ch.push(
        FakeFrame(id_=rx_id(motor_id), data=a2_reply(speed_dps, **kw), dlc=8)
    )


def _wait_feedback(actuator: Any, index: int, timeout: float = 2.0) -> float:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        val = actuator.get_feedback()[index]
        if not math.isnan(val):
            return float(val)
        time.sleep(0.005)
    raise AssertionError(f"feedback[{index}] still NaN after {timeout}s")


# --------------------------------------------------------------------- #
# Construction & command routing
# --------------------------------------------------------------------- #
def test_actuator_opens_can_channel_on_init(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Construction opens the CAN channel and goes bus-on."""
    make_actuator()
    assert (
        fake_ch.bus_on is True
    ), "Construction must take the CAN channel bus-on."


def test_actuator_sends_one_frame_per_motor(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """A command addressing two motors transmits one frame each."""
    act = make_actuator(motor_ids=(1, 2))
    act.apply({1: 0.5, 2: -0.3})
    assert (
        len(fake_ch.writes) == 2
    ), f"Each addressed motor must get its own frame, got {fake_ch.writes}"


def test_actuator_subset_command_leaves_others_untouched(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Addressing a subset emits frames only for the keyed motors."""
    act = make_actuator(motor_ids=(1, 2))
    act.apply({1: 0.5})
    assert (
        len(fake_ch.writes) == 1
    ), f"Only the keyed motor may be commanded, got {fake_ch.writes}"


def test_actuator_unconfigured_ids_produce_no_frames(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Motor IDs not in motor_ids are ignored, not sent."""
    act = make_actuator(motor_ids=(1, 2))
    act.apply({99: 0.5})
    assert (
        len(fake_ch.writes) == 0
    ), f"An unconfigured motor id must send nothing, got {fake_ch.writes}"


@pytest.mark.parametrize(
    ("motor_ids", "command", "expected_motors"),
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
    assert len(fake_ch.writes) == 1, (
        "The documented remap rule sends exactly one frame, got"
        f" {fake_ch.writes}"
    )
    # tx_id(1) == 0x141; motor 2 (positional) would be 0x142.
    assert fake_ch.writes[0].id == 0x141, (
        "The key must be read as a motor id, not an index, got"
        f" {fake_ch.writes[0].id:#05x}"
    )


def test_actuator_per_motor_scaling_exact_payload(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Each motor scales by its own max RPM; assert exact wire bytes.

    {1: 1.0, 2: 1.0} with max (100, 200) RPM must encode 600 and 1200
    deg/s -- verified at the byte level, not just by frame count.
    """
    act = make_actuator(motor_ids=(1, 2), max_actuation_speed=(100.0, 200.0))
    act.apply({1: 1.0, 2: 1.0})
    assert (
        len(fake_ch.writes) == 2
    ), f"Each motor must get its own frame, got {fake_ch.writes}"
    by_id = {f.id: bytes(f.data) for f in fake_ch.writes}
    assert by_id[tx_id(1)] == bytes(
        MyActuatorSpeedCommand(motor_id=1, speed_dps=100.0 * 6.0).to_bytes()
    ), f"Motor 1 must scale by its own max RPM, got {by_id[tx_id(1)]!r}"
    assert by_id[tx_id(2)] == bytes(
        MyActuatorSpeedCommand(motor_id=2, speed_dps=200.0 * 6.0).to_bytes()
    ), f"Motor 2 must scale by its own max RPM, got {by_id[tx_id(2)]!r}"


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
    assert fb.shape == (
        2,
    ), f"Feedback must have one entry per motor, got {fb.shape}"
    assert np.all(
        np.isnan(fb)
    ), f"A motor that never replied must read NaN, not a fake 0.0, got {fb}"


def test_feedback_reported_in_rpm_via_rx_thread(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """The RX thread decodes a reply; speed is converted deg/s -> RPM."""
    act = make_actuator(motor_ids=(1,))
    _feed(fake_ch, motor_id=1, speed_dps=90)
    assert _wait_feedback(act, 0) == pytest.approx(
        90 / 6.0
    ), "The RX thread must convert the reply from deg/s to RPM."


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
    spy_logger: MagicMock,
) -> None:
    """apply(wait=True) returns because feedback reached the setpoint.

    The matching reply is decoded BEFORE the wait starts polling, so the
    wait must exit on the reached condition -- proven by the feedback
    state and the absence of the timeout warning, not by wall-clock
    bounds.
    """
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
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
    assert "timed out" not in warnings, (
        "wait=True must return via the reached condition, not by "
        f"hitting the timeout; warnings: {warnings!r}"
    )


def test_wait_true_times_out_without_raising(
    make_actuator: Callable[..., Any],
    spy_logger: MagicMock,
) -> None:
    """A motor that never reports does not wedge the loop forever.

    wait=True is bounded by wait_timeout_s and logs instead of raising:
    the call returns, feedback is still NaN, and the timeout warning is
    the observable outcome (no elapsed-time window needed).
    """
    act = make_actuator(motor_ids=(1,), wait_timeout_s=_SHORT_WAIT_TIMEOUT_S)
    act.apply({1: 0.5}, wait=True)  # no replies fed -> stays NaN
    assert math.isnan(
        act.get_feedback()[0]
    ), "With no replies the motor must still be NaN after the wait."
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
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
    assert not rx_thread.is_alive(), "close() must join the RX thread."
    assert (
        fake_ch.bus_off_calls >= 1
    ), f"close() must take the channel bus-off, got {fake_ch.bus_off_calls}"
    assert (
        fake_ch.close_calls >= 1
    ), f"close() must release the channel, got {fake_ch.close_calls}"


def test_close_is_idempotent(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Calling close() twice does not double-close the channel."""
    act = make_actuator(motor_ids=(1,))
    act.close()
    after_first = fake_ch.close_calls
    act.close()
    assert (
        fake_ch.close_calls == after_first
    ), f"A second close() must not double-close, got {fake_ch.close_calls}"


def test_context_manager_closes(
    patched_canlib: FakeCanlib,
    fake_ch: FakeChannel,
    make_actuator_config: Callable[..., ActuatorConfigMyActuator],
) -> None:
    """The actuator is usable as a context manager."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    with ActuatorMyActuator(make_actuator_config(motor_ids=(1,))) as act:
        assert (
            act._rx_thread.is_alive()
        ), "Inside the context the RX thread must be running."
    assert fake_ch.close_calls >= 1, (
        "Leaving the context must release the channel, got"
        f" {fake_ch.close_calls}"
    )


# --------------------------------------------------------------------- #
# Mode, stop and emergency stop
# --------------------------------------------------------------------- #
def test_set_mode_accepts_speed(make_actuator: Callable[..., Any]) -> None:
    """The one supported mode is accepted without complaint."""
    act = make_actuator(motor_ids=(1,))

    act.set_mode("speed")

    assert (
        act.mode == "speed"
    ), f"The one supported mode must be stored, got {act.mode}"


@pytest.mark.parametrize("mode", ["current", "position", "torque"])
def test_set_mode_rejects_every_other_mode(
    make_actuator: Callable[..., Any], mode: str
) -> None:
    """Any other mode is refused rather than silently ignored.

    The driver speaks only the A2 speed command, so accepting a mode it
    cannot honor would leave the caller believing the motor switched.
    """
    act = make_actuator(motor_ids=(1,))

    with pytest.raises(ValueError, match="Unsupported actuation mode"):
        act.set_mode(mode)


def test_stop_commands_zero_speed_on_every_motor(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """stop() drives every configured motor to zero speed."""
    act = make_actuator(motor_ids=(1, 2, 3))
    fake_ch.writes.clear()

    act.stop()

    assert [f.id for f in fake_ch.writes] == [
        tx_id(m) for m in (1, 2, 3)
    ], f"stop() must reach every configured motor, got {fake_ch.writes}"
    for frame in fake_ch.writes:
        assert (
            frame.data
            == MyActuatorSpeedCommand(motor_id=0, speed_dps=0.0).to_bytes()
        ), "stop() must send an exact zero-speed setpoint"


def test_emergency_stop_sends_one_stop_frame_per_motor(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Every motor gets the 0x81 stop frame on its own TX id."""
    act = make_actuator(motor_ids=(1, 2, 3))
    fake_ch.writes.clear()

    act._send_emergency_stop()

    assert [f.id for f in fake_ch.writes] == [
        tx_id(m) for m in (1, 2, 3)
    ], f"Every motor must get its own stop frame, got {fake_ch.writes}"
    for motor_id, frame in zip((1, 2, 3), fake_ch.writes):
        assert (
            frame.data == MyActuatorStopCommand(motor_id=motor_id).to_bytes()
        ), "Each frame must be the 0x81 emergency-stop payload"


def test_emergency_stop_aborts_on_the_first_write_failure(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    spy_logger: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed write stops the sweep instead of hammering a dead handle.

    Emergency stop runs while the channel may already be gone, so once
    one write fails the rest are pointless: the contract is a single
    warning and no further frames, not one failure per motor.
    """
    act = make_actuator(motor_ids=(1, 2, 3))
    attempts: list[int] = []

    def failing_write(frame: Any) -> None:
        attempts.append(frame.id)
        if len(attempts) == 2:
            raise RuntimeError("channel handle is gone")

    monkeypatch.setattr(fake_ch, "write", failing_write)
    spy_logger.warning.reset_mock()

    act._send_emergency_stop()

    assert attempts == [tx_id(1), tx_id(2)], (
        "The sweep must abort at the failing motor, leaving motor 3 "
        f"untouched; attempted {attempts}"
    )
    assert (
        spy_logger.warning.call_count == 1
    ), "The abort must be reported once, not once per remaining motor"
    assert "aborting remaining stop frames" in str(
        spy_logger.warning.call_args_list[0][0][0]
    ), "A failed write must abort the sweep and say so."


def test_emergency_stop_tolerates_a_channel_without_write_sync(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend with no writeSync still gets its stop frames.

    ``_flush_tx`` is an optimization available on Kvaser handles only, so
    its absence must not be mistaken for a write failure and abort the
    sweep.
    """
    act = make_actuator(motor_ids=(1, 2))
    monkeypatch.delattr(type(fake_ch), "writeSync")
    fake_ch.writes.clear()

    act._send_emergency_stop()

    assert [f.id for f in fake_ch.writes] == [
        tx_id(1),
        tx_id(2),
    ], (
        "A backend without writeSync must still be stopped, got"
        f" {fake_ch.writes}"
    )


# --------------------------------------------------------------------- #
# Bus lock
# --------------------------------------------------------------------- #
def test_the_driver_holds_the_run_lock_until_closed(
    make_actuator: Callable[..., Any],
) -> None:
    """While the motors are driven, no operator tool may use the channel."""
    act = make_actuator(motor_ids=(1,))

    with pytest.raises(
        CanBusBusyError, match="A FlowGames run is using CAN channel 0"
    ):
        CanBusLock(0, "operator").acquire()

    act.close()
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "Closing the driver must release the run lock"


def test_startup_refuses_while_an_operator_tool_holds_the_bus(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """A run cannot start while a tool, the dashboard's scan say, is open.

    The lock is taken before the channel opens, so nothing reaches the bus.
    """
    with (
        CanBusLock(0, "operator"),
        pytest.raises(
            CanBusBusyError, match="An operator tool is using CAN channel 0"
        ),
    ):
        make_actuator(motor_ids=(1,))

    assert fake_ch.writes == [], "A refused run must send nothing"
    assert not fake_ch.bus_on, "A refused run must not go bus-on"


def test_a_failed_startup_releases_the_lock_and_the_channel(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A channel that will not go bus-on leaves no lock and no handle."""

    def _refuse() -> None:
        raise RuntimeError("canERR_NOTINITIALIZED")

    monkeypatch.setattr(fake_ch, "busOn", _refuse)

    with pytest.raises(RuntimeError, match="canERR_NOTINITIALIZED"):
        make_actuator(motor_ids=(1,))

    assert (
        fake_ch.close_calls == 1
    ), f"A failed startup must close the channel, got {fake_ch.close_calls}"
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "A failed startup must release the run lock"


def test_the_run_lock_is_on_the_configured_channel(
    make_actuator: Callable[..., Any],
) -> None:
    """A run on channel 1 locks channel 1 and leaves channel 0 free."""
    make_actuator(motor_ids=(1,), channel=1)

    with pytest.raises(CanBusBusyError, match="CAN channel 1"):
        CanBusLock(1, "operator").acquire()
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "Another channel must stay free"


# --------------------------------------------------------------------- #
# Watchdog
# --------------------------------------------------------------------- #
def _from_another_sender(
    ch: FakeChannel, arb_id: int, data: bytes | bytearray
) -> None:
    """Another sender's command on the bus, which the driver hears."""
    ch.push(FakeFrame(id_=arb_id, data=bytes(data), dlc=len(data)))


@pytest.mark.parametrize(
    ("arb_id", "data", "message"),
    [
        (
            tx_id(1),
            MyActuatorSpeedCommand(motor_id=1, speed_dps=90.0).to_bytes(),
            "Another sender sent command 0xA2 to motor 1",
        ),
        (
            tx_id(1),
            MyActuatorStopCommand(motor_id=1).to_bytes(),
            "Another sender sent command 0x81 to motor 1",
        ),
        (
            CANID_CONFIG_ARB_ID,
            MyActuatorSetIdCommand(new_id=7).to_bytes(),
            "Another sender sent command 0x79 on 0x300",
        ),
    ],
    ids=["speed", "stop", "set-id"],
)
def test_another_senders_command_latches_a_fault(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    arb_id: int,
    data: bytes,
    message: str,
) -> None:
    """A command to our motors that we did not send stops the run.

    The adapter never hands the driver its own frames (confirmed on the
    setup), so such a frame comes from another sender: a tool, or another
    machine on the bus. Every motor obeys 0x300, where motor IDs are read
    and changed, and the driver never uses it. Every later apply() raises,
    so the controller ends the run with fatal().
    """
    act = make_actuator(motor_ids=(1,))

    _from_another_sender(fake_ch, arb_id, data)
    fake_ch.wait_frames_handled(1)

    for _ in range(2):
        with pytest.raises(RuntimeError, match=message):
            act.apply({1: 0.0})


def test_a_command_to_another_motor_is_not_another_sender(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Motors another actuator drives on the same bus are its business."""
    act = make_actuator(motor_ids=(1,))

    _from_another_sender(
        fake_ch,
        tx_id(2),
        MyActuatorSpeedCommand(motor_id=2, speed_dps=90.0).to_bytes(),
    )
    fake_ch.wait_frames_handled(1)

    act.apply({1: 0.0})  # raises if motor 2's command were taken for ours


def test_the_first_command_from_another_sender_is_the_one_reported(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """Later commands from another sender keep the first fault."""
    act = make_actuator(motor_ids=(1, 2))

    _from_another_sender(
        fake_ch, tx_id(2), MyActuatorStopCommand(motor_id=2).to_bytes()
    )
    _from_another_sender(
        fake_ch,
        tx_id(1),
        MyActuatorSpeedCommand(motor_id=1, speed_dps=90.0).to_bytes(),
    )
    fake_ch.wait_frames_handled(2)

    with pytest.raises(
        RuntimeError, match="Another sender sent command 0x81 to motor 2"
    ):
        act.apply({1: 0.0})


def test_stop_still_zeroes_every_motor_after_a_fault(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """A latched fault blocks commands, never the stop that ends the run."""
    act = make_actuator(motor_ids=(1, 2))
    _from_another_sender(
        fake_ch, tx_id(1), MyActuatorStopCommand(motor_id=1).to_bytes()
    )
    fake_ch.wait_frames_handled(1)
    fake_ch.writes.clear()

    act.stop()

    assert [f.id for f in fake_ch.writes] == [
        tx_id(m) for m in (1, 2)
    ], f"stop() must still reach every motor, got {fake_ch.writes}"
    for frame in fake_ch.writes:
        assert (
            frame.data
            == MyActuatorSpeedCommand(motor_id=0, speed_dps=0.0).to_bytes()
        ), "stop() must still send an exact zero-speed setpoint"


def test_feedback_still_reads_after_a_fault(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """A latched fault blocks commands, not the speeds being reported."""
    act = make_actuator(motor_ids=(1,))
    _from_another_sender(
        fake_ch, tx_id(1), MyActuatorStopCommand(motor_id=1).to_bytes()
    )

    _feed(fake_ch, motor_id=1, speed_dps=60)

    assert _wait_feedback(act, 0) == pytest.approx(
        10.0
    ), "Feedback must keep updating after a fault"


# --------------------------------------------------------------------- #
# Construction guards
# --------------------------------------------------------------------- #
def test_init_without_canlib_raises_import_error(
    monkeypatch: pytest.MonkeyPatch,
    make_actuator_config: Callable[..., ActuatorConfigMyActuator],
) -> None:
    """Without the Kvaser driver the actuator refuses to be built.

    The module imports canlib lazily so the rest of the package works on
    a machine without it; the failure has to surface here rather than as
    an AttributeError on the first write.
    """
    from flowgames.actuation.hw.myactuator import actuator as actuator_module

    monkeypatch.setattr(actuator_module, "_canlib_module", None)

    with pytest.raises(ImportError, match="canlib"):
        actuator_module.ActuatorMyActuator(make_actuator_config())


def test_init_rejects_a_non_speed_mode(patched_canlib: FakeCanlib) -> None:
    """A config carrying another mode is refused by the driver too.

    ``ActuatorConfigMyActuator`` rejects such a mode at construction, so
    the guard is reached with a plain ``ActuatorConfig``: the driver does
    not rely on its own config class having validated the mode.
    """
    from flowgames.actuation.actuator import ActuatorConfig
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    config = ActuatorConfig(
        name="myactuator",
        actuator_model="MyActuator",
        actuation_mode="current",
    )

    with pytest.raises(ValueError, match="Unsupported actuation mode"):
        ActuatorMyActuator(config)  # pyright: ignore[reportArgumentType]

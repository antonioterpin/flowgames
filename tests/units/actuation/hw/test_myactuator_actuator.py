"""Exercise MyActuator commands, feedback, locking, faults, and shutdown.

The fake CAN library provides distinct timeout and read-error exceptions
so tests exercise the driver's error classification.
"""

import struct
import threading
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.myactuator.hw.protocol import (
    CANID_CONFIG_ARB_ID,
    MyActuatorCurrentCommand,
    MyActuatorSetIdCommand,
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    rx_id,
    tx_id,
)
from flowgames.can import CanBusBusyError, CanBusLock
from flowgames.utils import TimeoutError as FeedbackTimeoutError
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
        with actuator._synchronization_lock:
            sample = actuator._last_feedback.get(actuator.motor_ids[index])
            if sample is not None:
                return sample.speed_dps / 6.0
        time.sleep(0.005)
    raise AssertionError(f"feedback[{index}] not decoded after {timeout}s")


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


@pytest.mark.parametrize("operation", ["apply", "stop", "emergency_stop"])
def test_motor_batches_do_not_sleep(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Five-motor command and stop batches must not delay feedback reception."""
    motor_ids = (3, 4, 5, 8, 20)
    act = make_actuator(motor_ids=motor_ids)
    owner = threading.get_ident()
    original_sleep = time.sleep
    command_sleeps: list[float] = []

    def record_sleep(seconds: float) -> None:
        if threading.get_ident() == owner:
            command_sleeps.append(seconds)
        else:
            # Preserve background RX timing while observing command sleeps.
            original_sleep(seconds)

    with monkeypatch.context() as patch:
        patch.setattr(time, "sleep", record_sleep)
        if operation == "apply":
            act.apply({3: 0.5, 4: -0.5, 5: 0.0, 8: -1.0, 20: 1.0})
        elif operation == "stop":
            act.stop()
        else:
            act._send_emergency_stop()

    assert [frame.id for frame in fake_ch.writes] == [
        tx_id(mid) for mid in motor_ids
    ], "Every configured motor must receive its command or stop frame"
    assert command_sleeps == [], "Motor batches must not sleep between writes"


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
    """Unknown motor IDs fail explicitly without sending any frames."""
    act = make_actuator(motor_ids=(1, 2))
    with pytest.raises(ValueError, match="Command keys"):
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


@pytest.mark.parametrize("mode", ["speed", "current"])
def test_actuator_per_motor_scaling_exact_payload(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel, mode
) -> None:
    """Each motor scales by its own speed or current limit.

    {1: 1.0, 2: 1.0} with max (100, 200) RPM must encode 600 and 1200
    deg/s -- verified at the byte level, not just by frame count.
    """
    act = make_actuator(
        motor_ids=(1, 2),
        max_actuation_speed=(100.0, 200.0),
        max_actuation_current=(1000, 2000),
        actuation_mode=mode,
    )
    act.apply({1: 1.0, 2: 1.0})
    assert (
        len(fake_ch.writes) == 2
    ), f"Each motor must get its own frame, got {fake_ch.writes}"
    by_id = {f.id: bytes(f.data) for f in fake_ch.writes}
    assert by_id[tx_id(1)] == bytes(
        (
            MyActuatorSpeedCommand(1, 600)
            if mode == "speed"
            else MyActuatorCurrentCommand(1, 1)
        ).to_bytes()
    ), f"Motor 1 must scale by its own limit, got {by_id[tx_id(1)]!r}"
    assert by_id[tx_id(2)] == bytes(
        (
            MyActuatorSpeedCommand(2, 1200)
            if mode == "speed"
            else MyActuatorCurrentCommand(2, 2)
        ).to_bytes()
    ), f"Motor 2 must scale by its own limit, got {by_id[tx_id(2)]!r}"


# --------------------------------------------------------------------- #
# Feedback (background RX thread)
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["speed", "current", "position"])
def test_feedback_fails_before_first_complete_reply(
    make_actuator: Callable[..., Any],
    mode,
) -> None:
    """Neither the private nor public read fabricates startup measurements."""
    act = make_actuator(motor_ids=(1, 2), actuation_mode=mode)
    with pytest.raises(FeedbackTimeoutError, match="motors "):
        act._get_feedback()
    with pytest.raises(FeedbackTimeoutError, match="before startup"):
        act.get_feedback()
    assert act._feedback.shape == (
        0,
    ), "Startup failures must leave the public feedback cache empty."


def test_feedback_reported_in_rpm_via_rx_thread(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """The RX thread decodes a reply; speed is converted deg/s -> RPM."""
    act = make_actuator(motor_ids=(1,))
    _feed(fake_ch, motor_id=1, speed_dps=90)
    assert _wait_feedback(act, 0) == pytest.approx(
        90 / 6.0
    ), "The RX thread must convert the reply from deg/s to RPM."


@pytest.mark.parametrize("write_fails", [False, True])
@pytest.mark.parametrize("mode", ["speed", "current", "position"])
def test_feedback_timeout_preserves_last_complete_public_sample(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    write_fails: bool,
) -> None:
    """A failed poll raises in fresh mode and preserves the cached sample."""
    act = make_actuator(motor_ids=(1, 2), actuation_mode=mode)
    original_write = fake_ch.write

    def reply(frame: FakeFrame) -> None:
        """Reply with position or status data for the addressed motor."""
        original_write(frame)
        if mode == "position":
            payload = bytes([0x92, 0, 0, 0]) + struct.pack("<i", 81000)
            fake_ch.push(
                FakeFrame(id_=rx_id(frame.id - 0x140), data=payload, dlc=8)
            )
        else:
            _feed(fake_ch, frame.id - 0x140, 60, iq_raw=12)

    expected = {"speed": 10, "current": 120, "position": 0.25}[mode]
    monkeypatch.setattr(fake_ch, "write", reply)
    np.testing.assert_allclose(
        act.get_feedback(require_fresh=True), [expected, expected]
    )
    failed_write = (
        MagicMock(side_effect=OSError("CAN write failed"))
        if write_fails
        else original_write
    )
    monkeypatch.setattr(fake_ch, "write", failed_write)
    with pytest.raises(FeedbackTimeoutError, match="motors "):
        act.get_feedback(require_fresh=True)
    np.testing.assert_allclose(act.get_feedback(), [expected, expected])


@pytest.mark.parametrize(
    "frame",
    [
        FakeFrame(id_=rx_id(1), data=bytes([0xA2] + [0] * 7), dlc=4),  # dlc!=8
        FakeFrame(id_=rx_id(1), data=bytes([0x00] + [0] * 7), dlc=8),  # cmd!=A2
        FakeFrame(id_=rx_id(1), data=bytes([0xA2, 0, 0]), dlc=8),  # short
        FakeFrame(id_=rx_id(1), data=bytes([0x9C, 0, 0]), dlc=8),
        FakeFrame(id_=rx_id(1), data=bytes([0x9C] + [0] * 7), dlc=4),
        FakeFrame(
            id_=rx_id(1), data=bytes([0x9C] + [0] * 7), dlc=8, flags=0x20
        ),  # bus-error frame
        FakeFrame(
            id_=rx_id(9), data=bytes([0xA2] + [0] * 7), dlc=8
        ),  # other id
    ],
)
def test_malformed_frames_are_ignored(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel, frame: FakeFrame
) -> None:
    """Malformed frames cannot satisfy a feedback read.

    Covers dlc!=8, wrong command byte, short payload, and foreign ID.
    Waits until the RX thread has fully handled the frame before reading.
    """
    act = make_actuator(motor_ids=(1,))
    fake_ch.push(frame)
    fake_ch.wait_frames_handled(1)
    with pytest.raises(FeedbackTimeoutError):
        act.get_feedback()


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
    with pytest.raises(FeedbackTimeoutError):
        act.get_feedback()
    _feed(fake_ch, motor_id=1, speed_dps=120)
    assert _wait_feedback(act, 0) == pytest.approx(
        20.0
    ), "The RX loop must survive a read error and decode later replies."


# --------------------------------------------------------------------- #
# wait=True
# --------------------------------------------------------------------- #
# Short wait bound for the timeout test: long enough to be a real wait,
# short enough to keep the test fast.
_SHORT_WAIT_TIMEOUT_S = 0.1


@pytest.mark.parametrize("mode", ["speed", "current", "position"])
def test_wait_true_returns_when_feedback_reaches_setpoint(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    spy_logger: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    mode,
) -> None:
    """apply(wait=True) returns because feedback reached the setpoint.

    Each status request receives a matching reply. The feedback state and
    absence of a timeout warning prove that the reached condition succeeds.
    """
    act = make_actuator(
        motor_ids=(1,),
        max_actuation_speed=60.0,
        max_actuation_current=1000,
        actuation_mode=mode,
    )

    # Each status poll returns the measured setpoint, including nested waits.
    original_write = fake_ch.write

    def reply_to_status(frame):
        original_write(frame)
        if frame.data[0] == 0x9C:
            _feed(fake_ch, 1, 180, iq_raw=50)

        elif frame.data[0] == 0x92:
            payload = bytes([0x92, 0, 0, 0]) + struct.pack("<i", 27000)
            fake_ch.push(FakeFrame(id_=rx_id(1), data=payload, dlc=8))

    monkeypatch.setattr(fake_ch, "write", reply_to_status)
    act.apply({1: 0.5}, wait=True)

    assert act.get_feedback()[0] == pytest.approx(
        {"speed": 30.0, "current": 500.0, "position": 0.75}[mode]
    ), "Feedback must equal the mode-specific setpoint after wait=True."
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
    assert "timed out" not in warnings, (
        "wait=True must return via the reached condition, not by "
        f"hitting the timeout; warnings: {warnings!r}"
    )


def test_current_wait_times_out_without_raising(
    make_actuator: Callable[..., Any],
    spy_logger: MagicMock,
) -> None:
    """A motor that never reports does not wedge the loop forever.

    In current mode, wait=True is bounded by wait_timeout_s and logs
    instead of raising: the call returns without feedback, and the timeout
    warning is the observable outcome (no elapsed-time window needed).
    """
    act = make_actuator(
        motor_ids=(1,),
        actuation_mode="current",
        max_actuation_current=1000,
        wait_timeout_s=_SHORT_WAIT_TIMEOUT_S,
    )
    act.apply({1: 0.5}, wait=True)
    with pytest.raises(FeedbackTimeoutError):
        act.get_feedback()
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
    assert "timed out" in warnings, (
        "The bounded wait must log its timeout instead of raising; "
        f"warnings: {warnings!r}"
    )


def _motors_holding_speed(
    ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
    *,
    drop_first: tuple[int, ...] = (),
    silent: tuple[int, ...] = (),
) -> None:
    """Answer the bus as motors that keep their last speed command.

    Every motor replies to a status request with its speed, 0 until its
    first command arrives.

    Args:
        ch: Fake channel the actuator writes to.
        monkeypatch: Patches the channel's write.
        drop_first: Motors that miss their first speed command.
        silent: Motors that never reply.
    """
    speeds: dict[int, int] = {}
    dropped: set[int] = set()
    original_write = ch.write

    def write(frame: FakeFrame) -> None:
        original_write(frame)
        motor_id = frame.id - 0x140
        if motor_id in silent:
            return
        if frame.data[0] == MyActuatorSpeedCommand.COMMAND_BYTE:
            if motor_id in drop_first and motor_id not in dropped:
                dropped.add(motor_id)
                return
            (centi_dps,) = struct.unpack("<i", bytes(frame.data[4:8]))
            speeds[motor_id] = round(centi_dps / 100)
        elif frame.data[0] == 0x9C:
            _feed(ch, motor_id, speeds.get(motor_id, 0))

    monkeypatch.setattr(ch, "write", write)


@pytest.mark.parametrize(
    ("motors", "reason"),
    [
        ({"drop_first": (2,)}, r"motor 2 at 0\.0 RPM, target 60\.0 RPM$"),
        ({"silent": (2,)}, r"waiting for motors \[2\]"),
    ],
)
def test_speed_wait_raises_naming_the_motor_off_its_speed(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
    motors: dict[str, tuple[int, ...]],
    reason: str,
) -> None:
    """A motor that misses its speed command is reported, not waited out.

    It keeps its previous speed until the next command, so wait=True raises
    in speed mode, naming that motor alone, and the controller sends the
    command again. A motor that never replies is named by the feedback read.
    """
    _motors_holding_speed(fake_ch, monkeypatch, **motors)
    act = make_actuator(motor_ids=(1, 2), wait_timeout_s=_SHORT_WAIT_TIMEOUT_S)
    with pytest.raises(TimeoutError, match=reason):
        act.apply({1: 1.0, 2: 1.0}, wait=True)


def test_sending_a_missed_speed_command_again_starts_the_motor(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The controller's next attempt sends every frame again.

    Motor 2 misses the first command; the same command, applied again,
    brings both motors to speed.
    """
    _motors_holding_speed(fake_ch, monkeypatch, drop_first=(2,))
    act = make_actuator(motor_ids=(1, 2), wait_timeout_s=_SHORT_WAIT_TIMEOUT_S)
    with pytest.raises(TimeoutError, match="motor 2"):
        act.apply({1: 1.0, 2: -1.0}, wait=True)
    act.apply({1: 1.0, 2: -1.0}, wait=True)
    np.testing.assert_allclose(
        act.get_feedback(),
        [60.0, -60.0],
        err_msg="Both motors must run at their speeds after the resend.",
    )


def test_a_stopped_motor_reaches_zero_within_one_rpm(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped motor that reads one step off zero has reached its speed.

    A propeller set to 0 RPM has a 1 RPM limit, and 5 % of it is below the
    1 deg/s step of the speed reading, so the band is at least 1 RPM.
    """
    original_write = fake_ch.write

    def reply_one_step_off(frame: FakeFrame) -> None:
        original_write(frame)
        if frame.data[0] == 0x9C:
            _feed(fake_ch, 1, 1)

    monkeypatch.setattr(fake_ch, "write", reply_one_step_off)
    act = make_actuator(
        motor_ids=(1,),
        max_actuation_speed=1.0,
        wait_timeout_s=_SHORT_WAIT_TIMEOUT_S,
    )
    act.apply({1: 0.0}, wait=True)
    assert act.get_feedback()[0] == pytest.approx(
        1 / 6
    ), "The motor reads one deg/s step off zero."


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
    from flowgames.actuation.myactuator.hw.actuator import ActuatorMyActuator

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
    """Selecting the active speed mode is accepted."""
    act = make_actuator(motor_ids=(1,))

    act.set_mode("speed")

    assert (
        act.mode == "speed"
    ), f"The selected mode must be stored, got {act.mode}"


@pytest.mark.parametrize("mode", ["torque"])
def test_set_mode_rejects_every_other_mode(
    make_actuator: Callable[..., Any], mode: str
) -> None:
    """Any other mode is refused rather than silently ignored.

    Unknown modes must not change command or feedback units.
    """
    act = make_actuator(motor_ids=(1,))

    with pytest.raises(ValueError, match="Unsupported actuation mode"):
        act.set_mode(mode)


@pytest.mark.parametrize("mode", ["speed", "current", "position"])
def test_stop_commands_zero_speed_on_every_motor(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel, mode
) -> None:
    """stop() zeros speed/current and halts position without a target."""
    act = make_actuator(motor_ids=(1, 2, 3), actuation_mode=mode)
    fake_ch.writes.clear()

    act.stop()

    assert [f.id for f in fake_ch.writes] == [
        tx_id(m) for m in (1, 2, 3)
    ], f"stop() must reach every configured motor, got {fake_ch.writes}"
    for frame in fake_ch.writes:
        assert (
            frame.data
            == {
                "speed": MyActuatorSpeedCommand(0, 0),
                "current": MyActuatorCurrentCommand(0, 0),
                "position": MyActuatorStopCommand(0),
            }[mode].to_bytes()
        ), "stop() must zero speed or current, or halt position control"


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


def test_emergency_stop_continues_after_a_write_failure(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    spy_logger: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed stop must not prevent attempts for the remaining motors."""
    act = make_actuator(motor_ids=(1, 2, 3))
    attempts: list[int] = []

    def failing_write(frame: Any) -> None:
        attempts.append(frame.id)
        if len(attempts) == 2:
            raise RuntimeError("channel handle is gone")

    monkeypatch.setattr(fake_ch, "write", failing_write)
    spy_logger.warning.reset_mock()

    act._send_emergency_stop()

    assert attempts == [
        tx_id(1),
        tx_id(2),
        tx_id(3),
    ], "Every motor needs a stop attempt."
    assert spy_logger.warning.call_count == 1, "Report the failed stop."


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
@pytest.mark.parametrize("mode", ["speed", "current", "position"])
def test_the_driver_holds_the_run_lock_until_closed(
    make_actuator: Callable[..., Any],
    mode: str,
) -> None:
    """While the motors are driven, no operator tool may use the channel."""
    act = make_actuator(motor_ids=(1,), actuation_mode=mode)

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


@pytest.mark.parametrize("stage", ["bus_on", "rx_thread"])
def test_a_failed_startup_releases_the_lock_and_the_channel(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """A channel that will not go bus-on leaves no lock and no handle."""

    def _refuse(*_args: object) -> None:
        raise RuntimeError("canERR_NOTINITIALIZED")

    if stage == "bus_on":
        monkeypatch.setattr(fake_ch, "busOn", _refuse)
    else:
        monkeypatch.setattr(threading.Thread, "start", _refuse)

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
@pytest.mark.parametrize("mode", ["speed", "current", "position"])
def test_another_senders_command_latches_a_fault(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    arb_id: int,
    data: bytes,
    message: str,
    mode: str,
) -> None:
    """A command to our motors that we did not send stops the run.

    The adapter never hands the driver its own frames (confirmed on the
    setup), so such a frame comes from another sender: a tool, or another
    machine on the bus. Every motor obeys 0x300, where motor IDs are read
    and changed, and the driver never uses it. Every later apply() raises,
    so the controller ends the run with fatal().
    """
    act = make_actuator(motor_ids=(1,), actuation_mode=mode)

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


@pytest.mark.parametrize(
    ("mode", "payload"),
    [
        ("speed", MyActuatorSpeedCommand(0, 0.0).to_bytes()),
        ("current", MyActuatorCurrentCommand(0, 0.0).to_bytes()),
        ("position", MyActuatorStopCommand(0).to_bytes()),
    ],
)
def test_stop_still_zeroes_every_motor_after_a_fault(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    mode: str,
    payload: bytes,
) -> None:
    """A latched fault blocks commands, never the stop that ends the run."""
    act = make_actuator(motor_ids=(1, 2), actuation_mode=mode)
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
            frame.data == payload
        ), "stop() must send the mode's zero command or position halt"


def test_position_reference_cannot_resume_motion_after_a_bus_fault(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """A watchdog fault during initial feedback prevents the position target."""
    act = make_actuator(motor_ids=(1,), actuation_mode="position")
    write = fake_ch.write

    def reply(frame: FakeFrame) -> None:
        write(frame)
        if frame.data[0] == 0x92:
            _from_another_sender(
                fake_ch, tx_id(1), MyActuatorStopCommand(1).to_bytes()
            )
            fake_ch.push(
                FakeFrame(id_=rx_id(1), data=bytes([0x92] + [0] * 7), dlc=8)
            )

    monkeypatch.setattr(fake_ch, "write", reply)
    with pytest.raises(RuntimeError, match="Another sender"):
        act.apply({1: 0.0})
    assert [frame.data[0] for frame in fake_ch.writes] == [
        0x92
    ], "A fault heard while acquiring the reference must prevent motion"


@pytest.mark.parametrize("mode", ["speed", "current"])
def test_waiting_for_target_propagates_a_bus_fault(
    make_actuator, fake_ch, monkeypatch, mode
) -> None:
    """Fresh feedback at the target cannot conceal another sender's command."""
    act = make_actuator(motor_ids=(1,), actuation_mode=mode)
    write = fake_ch.write

    def reply(frame: FakeFrame) -> None:
        write(frame)
        if frame.data[0] == 0x9C:
            _from_another_sender(
                fake_ch, tx_id(1), MyActuatorStopCommand(1).to_bytes()
            )
            _feed(fake_ch, motor_id=1, speed_dps=0)

    monkeypatch.setattr(fake_ch, "write", reply)
    with pytest.raises(RuntimeError, match="Another sender"):
        act.apply({1: 0.0}, wait=True)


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
    from flowgames.actuation.myactuator.hw import actuator as actuator_module

    monkeypatch.setattr(actuator_module, "_canlib_module", None)

    with pytest.raises(ImportError, match="canlib"):
        actuator_module.ActuatorMyActuator(make_actuator_config())


def test_init_rejects_an_unknown_mode(patched_canlib: FakeCanlib) -> None:
    """The driver also rejects unknown modes in a generic config."""
    from flowgames.actuation.actuator import ActuatorConfig
    from flowgames.actuation.myactuator.hw.actuator import ActuatorMyActuator

    config = ActuatorConfig(
        name="myactuator",
        actuator_model="MyActuator",
        actuation_mode="speed",
    )

    object.__setattr__(config, "actuation_mode", "torque")
    with pytest.raises(ValueError, match="Unsupported actuation mode"):
        ActuatorMyActuator(config)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("failure", ["setBusParams", "busOn"])
def test_failed_initialization_closes_channel(
    patched_canlib,
    fake_ch,
    make_actuator_config,
    monkeypatch,
    failure,
) -> None:
    """Partially opened hardware handles must not leak on setup errors."""
    from flowgames.actuation.myactuator.hw.actuator import ActuatorMyActuator

    def fail(*args):
        raise RuntimeError("initialization failed")

    monkeypatch.setattr(fake_ch, failure, fail)
    with pytest.raises(RuntimeError, match="initialization failed"):
        ActuatorMyActuator(make_actuator_config())
    assert fake_ch.close_calls == 1, "The failed constructor must release CAN."
    assert (
        fake_ch.writes == []
    ), "Initialization failure must not send commands."


@pytest.mark.parametrize("command", [{-1: 0.5}, {99: 0.5}, {1: 0.5, 99: 0.5}])
def test_invalid_motor_keys_do_not_retarget_or_send_commands(
    make_actuator, fake_ch, command
) -> None:
    """Bad keys must not silently map to another motor or disappear."""
    actuator = make_actuator(motor_ids=(1, 2, 3))
    fake_ch.writes.clear()
    with pytest.raises(ValueError, match=r"keys|indices"):
        actuator.apply(command)
    assert fake_ch.writes == [], "Validate all motor addresses before writing."


def test_apply_after_close_does_not_write_to_released_channel(
    make_actuator, fake_ch
) -> None:
    """A released CAN handle must never receive another speed command."""
    actuator = make_actuator()
    actuator.close()
    fake_ch.writes.clear()
    with pytest.raises(RuntimeError, match="closed"):
        actuator.apply({1: 0.5})
    assert fake_ch.writes == [], "Closed channels must not receive commands."


def test_active_feedback_polls_all_motors_on_every_read(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """Repeated reads acquire changed measurements without speed commands."""
    act = make_actuator(motor_ids=(2, 8, 20))
    speeds = {2: 60, 8: -120, 20: 180}
    original_write = fake_ch.write

    def reply_to_status(frame):
        original_write(frame)
        assert bytes(frame.data) == bytes(
            [0x9C] + [0] * 7
        ), "Feedback polls must send a read-only 0x9C status request."
        mid = frame.id - 0x140
        payload = bytes([0x9C]) + a2_reply(speeds[mid])[1:]
        fake_ch.push(FakeFrame(id_=rx_id(mid), data=payload, dlc=8))

    monkeypatch.setattr(fake_ch, "write", reply_to_status)
    np.testing.assert_allclose(act.get_feedback(), [10, -20, 30])
    speeds[20] = 240
    np.testing.assert_allclose(act.get_feedback(), [10, -20, 40])
    assert [frame.id for frame in fake_ch.writes] == [
        tx_id(mid) for mid in (2, 8, 20, 2, 8, 20)
    ], "Every feedback read must poll every configured motor in order."


def test_active_feedback_partial_reply_times_out(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """Recent cached data cannot substitute for a reply to the current poll."""
    act = make_actuator(motor_ids=(2, 8, 20))
    _feed(fake_ch, 8, -120)
    fake_ch.wait_frames_handled(1)
    original_write = fake_ch.write

    def reply_only_motor_two(frame):
        original_write(frame)
        if frame.id == tx_id(2):
            _feed(fake_ch, 2, 60)

    monkeypatch.setattr(fake_ch, "write", reply_only_motor_two)
    with pytest.raises(FeedbackTimeoutError, match=r"motors \[8, 20\]"):
        act._get_feedback()
    with pytest.raises(FeedbackTimeoutError, match="before startup"):
        act.get_feedback()
    assert act._feedback.shape == (
        0,
    ), "Partial replies must not populate the public feedback cache."


def test_feedback_wait_is_bounded_and_does_not_hold_command_lock(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """A silent motor cannot block commands or extend waiting per motor."""
    act = make_actuator(motor_ids=(2, 8, 20))
    waiting = threading.Event()
    release_wait = threading.Event()
    original_wait_for = act._fb_condition.wait_for

    def observed_wait(predicate, timeout):
        assert timeout == pytest.approx(
            act.read_timeout_ms / 1000.0
        ), "Feedback must share one configured timeout across all motors."
        waiting.set()
        # Condition.wait releases the feedback lock, as the real wait does.
        original_wait_for(release_wait.is_set, timeout=2.0)
        return original_wait_for(predicate, timeout=timeout)

    monkeypatch.setattr(act._fb_condition, "wait_for", observed_wait)
    results = []

    def read():
        try:
            act._get_feedback()
        except FeedbackTimeoutError as error:
            results.append(error)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        assert waiting.wait(
            1.0
        ), "The feedback reader must enter its wait within one second."
        assert act._synchronization_lock.acquire(
            timeout=0.5
        ), "Feedback waiting must release the command lock."
        try:
            act.apply({2: 0.5})
            assert (
                fake_ch.writes[-1].data[0] == 0xA2
            ), "Commands must reach CAN while feedback is waiting."
        finally:
            act._synchronization_lock.release()
    finally:
        release_wait.set()
        with act._fb_condition:
            act._fb_condition.notify_all()
        reader.join(timeout=1.0)
    assert (
        not reader.is_alive()
    ), "The feedback reader must terminate after its bounded wait."
    assert (
        len(results) == 1
    ), "The timed-out feedback read must report exactly one error."
    assert isinstance(
        results[0], FeedbackTimeoutError
    ), "The feedback read must fail with FeedbackTimeoutError."


def test_status_write_failure_does_not_skip_other_motors(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """A failed request must not prevent acquisition from remaining motors."""
    act = make_actuator(motor_ids=(2, 8, 20))
    attempts = []

    def fail_motor_eight(frame):
        attempts.append(frame.id)
        if frame.id == tx_id(8):
            raise RuntimeError("TX failed")
        mid = frame.id - 0x140
        fake_ch.push(
            FakeFrame(
                id_=rx_id(mid), data=bytes([0x9C]) + a2_reply(60)[1:], dlc=8
            )
        )

    monkeypatch.setattr(fake_ch, "write", fail_motor_eight)
    with pytest.raises(FeedbackTimeoutError, match=r"motors \[8\]"):
        act._get_feedback()
    assert attempts == [
        tx_id(mid) for mid in (2, 8, 20)
    ], "A failed status write must not skip polls for the remaining motors."


def test_rx_reads_share_command_lock(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """RX must not access the shared CAN handle during a command write."""
    act = make_actuator(motor_ids=(2,))
    read_called = threading.Event()
    original_read = fake_ch.read

    def observe_read(timeout):
        assert timeout == 0, "The receiver must use nonblocking CAN reads."
        read_called.set()
        return original_read(timeout=timeout)

    monkeypatch.setattr(fake_ch, "read", observe_read)
    with act._synchronization_lock:
        read_called.clear()
        assert not read_called.wait(
            0.03
        ), "The receiver must not read CAN while the command lock is held."
    assert read_called.wait(
        1.0
    ), "The receiver must resume CAN reads after the command lock is released."


def test_close_while_rx_waits_for_command_lock(make_actuator) -> None:
    """Shutdown must let RX exit even when close owns the command lock."""
    act = make_actuator(motor_ids=(2,))
    with act._synchronization_lock:
        act.close()
        assert (
            not act._rx_thread.is_alive()
        ), "Close must terminate the receiver while holding the command lock."


@pytest.mark.parametrize("shape", [(0,), (1,), (2, 1)])
def test_public_feedback_rejects_incorrect_shape(
    make_actuator, monkeypatch, shape
) -> None:
    """An invalid cache shape must never be published as motor speed."""
    act = make_actuator(motor_ids=(1, 2))
    monkeypatch.setattr(act, "_get_feedback", lambda: np.ones(shape))
    with pytest.raises(FeedbackTimeoutError, match="no complete feedback"):
        act.get_feedback()


def test_rx_ignores_none_and_decodes_next_reply(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """A backend returning None cannot terminate the receiver thread."""
    act = make_actuator(motor_ids=(1,))
    original_read = fake_ch.read
    returned_none = threading.Event()

    def read(timeout):
        if not returned_none.is_set():
            returned_none.set()
            return None
        return original_read(timeout=timeout)

    monkeypatch.setattr(fake_ch, "read", read)
    assert returned_none.wait(
        1.0
    ), "The receiver must exercise the backend response that returns None."
    _feed(fake_ch, 1, 120)
    assert _wait_feedback(act, 0) == pytest.approx(
        20
    ), "The receiver must decode the next reply after a None response."
    assert (
        act._rx_thread.is_alive()
    ), "A None response must not terminate the receiver thread."


def test_mode_switch_stops_and_requires_new_feedback(make_actuator, fake_ch):
    """Changing modes stops the motor and cannot reuse old-unit feedback."""
    act = make_actuator()
    for mode in ("current", "position", "speed"):
        fake_ch.writes.clear()
        act.set_mode(mode)
        assert (
            act.mode == mode
        ), "Switching control modes must store the selected mode"
        assert [f.data[0] for f in fake_ch.writes] == [0x81], (
            "Mode switches must stop the motor before changing command " "units"
        )
        fake_ch.writes.clear()
        act.set_mode(mode)
        assert (
            not fake_ch.writes
        ), "Selecting the active control mode again must send no CAN commands"
        with pytest.raises(FeedbackTimeoutError):
            act.get_feedback()


def test_position_mapping_retains_and_reacquires_reference(
    make_actuator, fake_ch, monkeypatch
):
    """Map limits within the starting turn until leaving position mode."""
    act = make_actuator(
        actuation_mode="position", position_min=0.1, position_max=0.9
    )
    angle = [-79200]  # -2.2 revolutions: reference revolution is -3.
    original = fake_ch.write

    def reply(frame):
        original(frame)
        if frame.data[0] == 0x92:
            payload = bytes([0x92, 0, 0, 0]) + struct.pack("<i", angle[0])
            fake_ch.push(FakeFrame(id_=rx_id(1), data=payload, dlc=8))

    monkeypatch.setattr(fake_ch, "write", reply)
    for command, expected in [(-1, -2.9), (0, -2.5), (1, -2.1)]:
        act.apply({1: command})
        payload = fake_ch.writes[-1].data
        assert (
            payload[0] == 0xA4
        ), "Position control must send an absolute position command"
        assert struct.unpack("<H", payload[2:4])[0] == 360, (
            "Position commands must encode the speed limit in degrees "
            "per second"
        )
        assert struct.unpack("<i", payload[4:8])[0] / 36000 == pytest.approx(
            expected
        ), (
            "Normalized position targets must stay within the limits of the "
            "initial reference turn"
        )
        angle[0] = 72000  # Feedback crossing a turn must not move the limits.
        act.get_feedback()
    act.set_mode("speed")
    act.set_mode("position")
    act.apply({1: 0})
    assert struct.unpack("<i", fake_ch.writes[-1].data[4:8])[0] == 90000, (
        "Reentering position mode must acquire a new reference turn from "
        "current feedback"
    )


def test_position_requires_initial_feedback(make_actuator, fake_ch):
    """No position target is sent without an accurate starting reference."""
    act = make_actuator(actuation_mode="position")
    with pytest.raises(FeedbackTimeoutError):
        act.apply({1: 0})
    assert [f.data[0] for f in fake_ch.writes] == [0x92], (
        "Position control must request the starting angle without sending a "
        "target when feedback is unavailable"
    )


def test_feedback_subset_never_queries_propellers(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """Silent propellers cannot block cylinder telemetry or prevent commands."""
    act = make_actuator(
        motor_ids=(3, 4, 5, 8, 20), feedback_motor_ids=[5, 3, 4]
    )
    original_write = fake_ch.write

    def reply(frame):
        original_write(frame)
        if frame.data[0] == 0x9C:
            mid = frame.id - 0x140
            _feed(fake_ch, mid, mid * 60)

    monkeypatch.setattr(fake_ch, "write", reply)
    np.testing.assert_allclose(act.get_feedback(), [50, 30, 40])
    assert [f.id for f in fake_ch.writes] == [
        tx_id(5),
        tx_id(3),
        tx_id(4),
    ], "Only selected cylinder IDs may receive status requests."

    fake_ch.writes.clear()
    act.apply({8: 1.0, 20: -1.0})
    assert [f.id for f in fake_ch.writes] == [
        tx_id(8),
        tx_id(20),
    ], "Unmonitored propellers must remain commandable."

    fake_ch.writes.clear()
    warning = MagicMock()
    monkeypatch.setattr(act._episodic_logger, "warning", warning)
    act.apply({3: 0.5}, wait=True)
    warning.assert_not_called()
    assert all(
        f.id not in (tx_id(8), tx_id(20)) for f in fake_ch.writes
    ), "Waiting for a cylinder must not query propellers."

    fake_ch.writes.clear()
    act.stop()
    assert {f.id for f in fake_ch.writes} == {
        tx_id(mid) for mid in (3, 4, 5, 8, 20)
    }, "Stopping must still address every motor, including propellers."


@pytest.mark.parametrize(
    ("mode", "wait"), [("speed", True), ("position", False)]
)
def test_unmonitored_motor_cannot_claim_verified_motion(
    make_actuator, fake_ch, mode, wait
) -> None:
    """Reject motion needing an excluded measurement before sending frames."""
    act = make_actuator(
        motor_ids=(3, 8), feedback_motor_ids=[3], actuation_mode=mode
    )
    with pytest.raises(ValueError, match="feedback_motor_ids"):
        act.apply({8: 0.5}, wait=wait)
    assert (
        not fake_ch.writes
    ), "Invalid feedback-dependent motion sends nothing."


def test_fresh_feedback_propagates_closed_channel_error(
    make_actuator: Callable[..., Any],
) -> None:
    """Fresh feedback exposes a closed channel even before the first sample."""
    act = make_actuator(motor_ids=(1,))
    act.close()
    with pytest.raises(RuntimeError, match="CAN channel is closed"):
        act.get_feedback(require_fresh=True)

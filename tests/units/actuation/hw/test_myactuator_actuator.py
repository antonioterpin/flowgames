"""Runtime tests for a single MyActuator on a fake CAN bus.

Covers command routing & exact payloads, the background RX thread,
fresh-feedback timeouts, malformed-frame handling, real-vs-timeout read
errors, and lifecycle/close. Bus-wide motor discovery lives in
``test_myactuator_scan_bus.py`` and channel discovery in
``test_myactuator_discovery.py``.

The fake canlib stack (``tests/support/fake_canlib.py``) exposes a *real*
``CanNoMsg`` exception class (not a generic ``Exception``) so the
actuator's "only a timeout is benign" contract is actually exercised.
"""

import threading
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.hw.myactuator.protocol import (
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    rx_id,
    tx_id,
)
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
def test_feedback_fails_before_first_complete_reply(
    make_actuator: Callable[..., Any],
) -> None:
    """Neither the private nor public read fabricates startup measurements."""
    act = make_actuator(motor_ids=(1, 2))
    with pytest.raises(FeedbackTimeoutError, match="motors "):
        act._get_feedback()
    with pytest.raises(FeedbackTimeoutError, match="before startup"):
        act.get_feedback()
    assert act._feedback.shape == (0,)


def test_feedback_reported_in_rpm_via_rx_thread(
    make_actuator: Callable[..., Any], fake_ch: FakeChannel
) -> None:
    """The RX thread decodes a reply; speed is converted deg/s -> RPM."""
    act = make_actuator(motor_ids=(1,))
    _feed(fake_ch, motor_id=1, speed_dps=90)
    assert _wait_feedback(act, 0) == pytest.approx(
        90 / 6.0
    ), "The RX thread must convert the reply from deg/s to RPM."


def test_feedback_timeout_preserves_last_complete_public_sample(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """A missed poll raises privately and preserves the public sample."""
    act = make_actuator(motor_ids=(1, 2))
    original_write = fake_ch.write

    def reply(frame):
        original_write(frame)
        _feed(fake_ch, frame.id - 0x140, 60)

    monkeypatch.setattr(fake_ch, "write", reply)
    np.testing.assert_allclose(act.get_feedback(), [10, 10])
    monkeypatch.setattr(fake_ch, "write", original_write)
    with pytest.raises(FeedbackTimeoutError, match="motors "):
        act._get_feedback()
    np.testing.assert_allclose(act.get_feedback(), [10, 10])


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


def test_wait_true_returns_when_feedback_reaches_setpoint(
    make_actuator: Callable[..., Any],
    fake_ch: FakeChannel,
    spy_logger: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apply(wait=True) returns because feedback reached the setpoint.

    Each status request receives a matching reply. The feedback state and
    absence of a timeout warning prove that the reached condition succeeds.
    """
    act = make_actuator(
        motor_ids=(1,),
        max_actuation_speed=60.0,
    )

    # Each status poll returns the measured setpoint, including nested waits.
    original_write = fake_ch.write

    def reply_to_status(frame):
        original_write(frame)
        if frame.data[0] == 0x9C:
            _feed(fake_ch, 1, 180)

    monkeypatch.setattr(fake_ch, "write", reply_to_status)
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
    the call returns without feedback, and the timeout warning is
    the observable outcome (no elapsed-time window needed).
    """
    act = make_actuator(motor_ids=(1,), wait_timeout_s=_SHORT_WAIT_TIMEOUT_S)
    act.apply({1: 0.5}, wait=True)
    with pytest.raises(FeedbackTimeoutError):
        act.get_feedback()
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


@pytest.mark.parametrize("failure", ["setBusParams", "busOn"])
def test_failed_initialization_closes_channel(
    patched_canlib,
    fake_ch,
    make_actuator_config,
    monkeypatch,
    failure,
) -> None:
    """Partially opened hardware handles must not leak on setup errors."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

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
        assert bytes(frame.data) == bytes([0x9C] + [0] * 7)
        mid = frame.id - 0x140
        payload = bytes([0x9C]) + a2_reply(speeds[mid])[1:]
        fake_ch.push(FakeFrame(id_=rx_id(mid), data=payload, dlc=8))

    monkeypatch.setattr(fake_ch, "write", reply_to_status)
    np.testing.assert_allclose(act.get_feedback(), [10, -20, 30])
    speeds[20] = 240
    np.testing.assert_allclose(act.get_feedback(), [10, -20, 40])
    assert [frame.id for frame in fake_ch.writes] == [
        tx_id(mid) for mid in (2, 8, 20, 2, 8, 20)
    ]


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
    assert act._feedback.shape == (0,)


def test_feedback_wait_is_bounded_and_does_not_hold_command_lock(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """A silent motor cannot block commands or extend waiting per motor."""
    act = make_actuator(motor_ids=(2, 8, 20))
    waiting = threading.Event()
    release_wait = threading.Event()
    original_wait_for = act._fb_condition.wait_for

    def observed_wait(predicate, timeout):
        assert timeout == pytest.approx(act.read_timeout_ms / 1000.0)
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
        assert waiting.wait(1.0)
        assert act._synchronization_lock.acquire(timeout=0.5)
        try:
            act.apply({2: 0.5})
            assert fake_ch.writes[-1].data[0] == 0xA2
        finally:
            act._synchronization_lock.release()
    finally:
        release_wait.set()
        with act._fb_condition:
            act._fb_condition.notify_all()
        reader.join(timeout=1.0)
    assert not reader.is_alive()
    assert len(results) == 1
    assert isinstance(results[0], FeedbackTimeoutError)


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
    assert attempts == [tx_id(mid) for mid in (2, 8, 20)]


def test_rx_reads_share_command_lock(
    make_actuator, fake_ch, monkeypatch
) -> None:
    """RX must not access the shared CAN handle during a command write."""
    act = make_actuator(motor_ids=(2,))
    read_called = threading.Event()
    original_read = fake_ch.read

    def observe_read(timeout):
        assert timeout == 0
        read_called.set()
        return original_read(timeout=timeout)

    monkeypatch.setattr(fake_ch, "read", observe_read)
    with act._synchronization_lock:
        read_called.clear()
        assert not read_called.wait(0.03)
    assert read_called.wait(1.0)


def test_close_while_rx_waits_for_command_lock(make_actuator) -> None:
    """Shutdown must let RX exit even when close owns the command lock."""
    act = make_actuator(motor_ids=(2,))
    with act._synchronization_lock:
        act.close()
        assert not act._rx_thread.is_alive()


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
    assert returned_none.wait(1.0)
    _feed(fake_ch, 1, 120)
    assert _wait_feedback(act, 0) == pytest.approx(20)
    assert act._rx_thread.is_alive()

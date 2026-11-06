"""KSTX06plus driver tests using a fake joint bus.

Cover startup, motion limits, target validation, feedback, bus ownership and
shutdown. Over-current tests check both policies, per-joint trip limits and
fault-triggered shutdown without changing the feedback shape. Wall tests
check that the joints move together and that no streamed pose takes link 7's
tip past the wall, with poses changing every step.
"""

import re
import struct
import time
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.actuator import ActuationMode, ActuatorConfig
from flowgames.actuation.hw.kstx06plus.actuator import (
    SETPOINT_PERIOD_S,
    ActuatorKstx06Plus,
)
from flowgames.actuation.hw.kstx06plus.config import (
    JOINT_ACCELERATION_LIMIT_DEG_S2,
    JOINT_VELOCITY_LIMIT_DEG_S,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.hw.kstx06plus.protocol import (
    SET_ANGLE_TAG,
    Kstx06PlusActivateCommand,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusHeartbeatCommand,
    Kstx06PlusReply,
    Kstx06PlusSetAngleCommand,
    MessageType,
    arbitration_id,
    parse_arbitration_id,
)
from flowgames.actuation.shared import kstx06plus_wall as wall_module
from flowgames.actuation.shared.kstx06plus import link_tip_mm
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap
from flowgames.actuation.shared.kstx06plus_wall import (
    project_into_wall,
    scale_into_wall,
)
from flowgames.can import CanBusBusyError, CanBusLock
from tests.support.fake_canlib import (
    EXT,
    VIRTUAL_CAP,
    FakeCanlib,
    FakeChannel,
    FakeFrame,
    patch_canlib,
)
from tests.support.fake_kstx06plus import BROADCAST_NODE, FakeKstx06PlusBus

_DRIVER = "flowgames.actuation.hw.kstx06plus.actuator"

NODES = (101, 102, 103, 104, 105, 106, 107)
SIGNS = (1, -1, 1, -1, 1, -1, 1)

# Staleness window so wide that event-driven telemetry never expires
# mid-test, even on a loaded machine.
_NO_STALE_WINDOW_S = 60.0
# Bound for the tests that expect a timeout: long enough to be a real
# wait, short enough to keep the suite fast.
_SHORT_TIMEOUT_S = 0.1
# Staleness window for the staleness test, and a clock jump past it.
_STALE_WINDOW_S = 0.05
_PAST_STALE_JUMP_S = 3 * _STALE_WINDOW_S
# Long enough for several setpoint ticks, to show none were sent.
_QUIET_WINDOW_S = 5 * SETPOINT_PERIOD_S


def _config(**overrides: Any) -> ActuatorConfigKstx06Plus:
    """A valid seven-joint config, with per-test overrides."""
    values: dict[str, Any] = {
        "name": "foil",
        "actuator_model": "KSTX06plus",
        "joint_nodes": NODES,
        "joint_signs": SIGNS,
        "feedback_stale_after_s": _NO_STALE_WINDOW_S,
    }
    values.update(overrides)
    return ActuatorConfigKstx06Plus(**values)


@pytest.fixture
def firmware(monkeypatch: pytest.MonkeyPatch) -> FakeKstx06PlusBus:
    """Seven fake joints on a fake Kvaser channel, wired into the driver."""
    bus = FakeKstx06PlusBus(NODES)
    patch_canlib(monkeypatch, FakeCanlib(bus), module=_DRIVER)
    return bus


@pytest.fixture
def make_actuator(
    firmware: FakeKstx06PlusBus,
) -> Generator[Callable[..., ActuatorKstx06Plus], None, None]:
    """Factory building drivers on the fake bus, closed in teardown."""
    created: list[ActuatorKstx06Plus] = []

    def _make(**overrides: Any) -> ActuatorKstx06Plus:
        actuator = ActuatorKstx06Plus(_config(**overrides))
        created.append(actuator)
        return actuator

    yield _make
    for actuator in created:
        actuator.close()


def _commands(
    firmware: FakeKstx06PlusBus, start: int = 0
) -> list[tuple[int, str]]:
    """(node, command name) of every frame written since index ``start``."""
    commands = []
    for frame in firmware.writes[start:]:
        _, node = parse_arbitration_id(frame.id)
        payload = bytes(frame.data)
        if payload.startswith(SET_ANGLE_TAG):
            commands.append((node, SET_ANGLE_TAG.decode()))
        else:
            commands.append((node, payload.decode()))
    return commands


@pytest.mark.parametrize("direction", [-1.0, 1.0])
@pytest.mark.parametrize(
    ("limits", "wall_mm"),
    [
        ((2.5,) * 7, 10.0),
        ((5.0,) * 7, 25.0),
        ((2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0), 25.0),
    ],
    ids=["narrow", "default-range", "per-joint"],
)
def test_tip_limit_scales_partial_commands_at_every_joint_range(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    direction: float,
    limits: tuple[float, ...],
    wall_mm: float,
) -> None:
    """Scale the complete pose, including targets not named in the command."""
    actuator = make_actuator(max_angle_deg=limits, wall_limit_mm=wall_mm)
    actuator.apply({0: direction})
    actuator.apply({node: direction for node in NODES[1:]})
    expected, factor = scale_into_wall(direction * np.array(limits), wall_mm)
    assert factor < 1.0, "The test pose must need scaling"
    np.testing.assert_allclose(
        [actuator._targets[n] * sign for n, sign in zip(NODES, SIGNS)], expected
    )
    actuator.apply(dict.fromkeys(NODES, 0.0))
    np.testing.assert_array_equal(
        [actuator._targets[n] * sign for n, sign in zip(NODES, SIGNS)],
        np.zeros(len(NODES)),
    )


def _wait_until(
    predicate: Callable[[], bool], what: str, timeout: float = 2.0
) -> None:
    """Poll ``predicate`` until it holds, failing after ``timeout``."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Timed out after {timeout}s waiting for {what}"
            )
        time.sleep(0.002)


def _settled_on(firmware: FakeKstx06PlusBus, node: int, angle: float) -> bool:
    """Whether ``node``'s latest setpoint is ``angle``, its ramp finished."""
    sent = firmware.setpoints[node]
    return bool(sent) and sent[-1] == pytest.approx(angle)


def _warnings(spy_logger: MagicMock) -> str:
    """Every warning the driver logged, joined into one string."""
    return " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)


def _all_inactive(firmware: FakeKstx06PlusBus) -> bool:
    """Whether every joint is back in DIAG mode, its H-bridge off."""
    return not any(joint.active for joint in firmware.joints.values())


# --------------------------------------------------------------------- #
# Startup
# --------------------------------------------------------------------- #
def test_startup_deactivates_then_activates_every_joint(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Construction sends _DIAG_ to every joint, then _ACTIVE_ and a hold.

    _DIAG_ first puts every joint in a known mode whatever state the last
    session left it in. Each _ACTIVE_ is followed straight away by a
    setpoint to the same joint, before the next joint is activated.
    """
    make_actuator()

    expected = [(n, "_DIAG_") for n in NODES]
    for n in NODES:
        expected += [(n, "_ACTIVE_"), (n, "_SA_")]
    sent = _commands(firmware)[: len(expected)]
    assert (
        sent == expected
    ), f"Startup must be _DIAG_, then _ACTIVE_ and _SA_ per joint, got {sent}"
    assert all(
        joint.active for joint in firmware.joints.values()
    ), "Every joint must be active once construction returns"


def test_each_joint_is_held_where_it_stands_as_it_activates(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """The setpoint right behind each _ACTIVE_ is that joint's measured angle.

    On _ACTIVE_ the firmware servos to the last setpoint it received since
    boot, 0 deg if none, not to where the joint stands. It handles a
    joint's commands in order, so this setpoint moves the joint's
    reference to where it stands straight after the activation.
    """
    resting = {
        101: 3.0,
        102: -1.5,
        103: 0.0,
        104: 4.25,
        105: -4.0,
        106: 0.5,
        107: -0.25,
    }
    for node, angle in resting.items():
        firmware.joints[node].angle_deg = angle

    make_actuator()

    writes = list(firmware.writes)
    for node, angle in resting.items():
        activation = next(
            i
            for i, frame in enumerate(writes)
            if frame.id == arbitration_id(MessageType.COMMAND, node)
            and bytes(frame.data) == Kstx06PlusActivateCommand().to_bytes()
        )
        hold = writes[activation + 1]
        assert hold.id == arbitration_id(
            MessageType.COMMAND, node
        ), f"The frame after joint {node}'s _ACTIVE_ must go to joint {node}"
        assert (
            bytes(hold.data) == Kstx06PlusSetAngleCommand(angle).to_bytes()
        ), f"Joint {node} must be held at its measured {angle} deg"


def test_startup_recovers_a_joint_left_active_by_a_crash(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint still active from an aborted session does not block startup.

    Sent straight away, _ACTIVE_ would be refused with _E1_; the _DIAG_
    sent first deactivates the joint so the activation succeeds.
    """
    firmware.joints[104].active = True

    make_actuator()

    assert all(
        joint.active for joint in firmware.joints.values()
    ), "A joint left active must be deactivated, then activated again"


def test_startup_refuses_when_a_joint_is_silent(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint sending no telemetry stops startup before any activation.

    A silent joint means a wrong node, an unpowered foil or a wrong
    bitrate; activating the others would leave the foil half-driven.
    """
    firmware.joints[105].streams = False

    with pytest.raises(
        RuntimeError, match=r"telemetry from joint node\(s\) \[105\]"
    ):
        make_actuator(startup_timeout_s=_SHORT_TIMEOUT_S)

    assert all(
        name != "_ACTIVE_" for _, name in _commands(firmware)
    ), "No joint may be activated when one is silent"
    assert (
        firmware.close_calls == 1
    ), "A failed startup must release the channel it opened"


def test_startup_refuses_when_a_joint_does_not_answer(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint that streams but never answers _DIAG_ stops startup."""
    firmware.joints[102].answers = False

    with pytest.raises(RuntimeError, match=r"\[102\] did not answer _DIAG_"):
        make_actuator(startup_timeout_s=_SHORT_TIMEOUT_S)

    assert all(
        name != "_ACTIVE_" for _, name in _commands(firmware)
    ), "No joint may be activated when one does not answer"


def test_startup_refuses_when_a_joint_will_not_activate(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint refusing _ACTIVE_ fails startup and leaves no joint active.

    The joints that did activate are deactivated again, so a failed
    startup never leaves part of the foil holding position.
    """
    firmware.joints[106].refuses_activation = True

    with pytest.raises(RuntimeError, match="Joint node 106 refused _ACTIVE_"):
        make_actuator(startup_timeout_s=_SHORT_TIMEOUT_S)

    assert _all_inactive(
        firmware
    ), "After a failed activation every joint must be back in DIAG mode"


def test_frames_are_extended_and_unpadded(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Every frame uses a 29-bit command ID and its exact length.

    The firmware refuses a padded frame, and only reads 29-bit IDs.
    """
    actuator = make_actuator()
    actuator.apply({0: 0.5})
    _wait_until(lambda: bool(firmware.setpoints[101]), "a streamed setpoint")

    for frame in list(firmware.writes):
        message_type, _ = parse_arbitration_id(frame.id)
        assert frame.flags & EXT, f"Frame {frame.id:#x} must be extended"
        assert frame.dlc == len(
            frame.data
        ), f"Frame {bytes(frame.data)!r} must not be padded"
        assert (
            message_type == MessageType.COMMAND
        ), f"The driver may only send commands, got type {message_type}"


# --------------------------------------------------------------------- #
# Setpoints
# --------------------------------------------------------------------- #
def test_setpoint_period_matches_the_telemetry_tick() -> None:
    """Setpoints stream every 10 ms, the joints' telemetry period."""
    assert (
        SETPOINT_PERIOD_S == 0.01
    ), "The setpoint stream must run at the 10 ms telemetry rate"


def test_every_joint_holds_where_it_stands_until_first_commanded(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Until the first command, each joint is streamed its measured angle.

    The stream starts with the activation, so no joint is left on a
    reference the firmware chose, and nothing moves before it is commanded.
    """
    resting = dict.fromkeys(NODES, 0.0) | {101: 3.0, 104: -2.5}
    for node, angle in resting.items():
        firmware.joints[node].angle_deg = angle

    make_actuator()

    _wait_until(
        lambda: all(len(firmware.setpoints[n]) >= 3 for n in NODES),
        "the hold to be streamed to every joint",
    )
    for node, angle in resting.items():
        assert set(firmware.setpoints[node]) == {
            angle
        }, f"Joint {node} must be held at {angle} deg until commanded"


def test_setpoints_stream_every_tick(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """One apply() keeps its target streaming, not sent once.

    apply() only stores the target; the sender thread sends a setpoint
    each tick, stepping it toward the target.
    """
    actuator = make_actuator()

    result = actuator.apply({0: 0.2})

    assert result == {}, f"A hardware apply() must return {{}}, got {result}"
    _wait_until(
        lambda: len(firmware.setpoints[101]) >= 3,
        "the target to be streamed repeatedly",
    )


@pytest.mark.parametrize(
    ("overrides", "command", "node", "wire_angle"),
    [
        ({}, {0: 1.0}, 101, 5.0),
        ({}, {1: 0.5}, 102, -2.5),
        (
            {"max_angle_deg": (5.0, 5.0, 4.0, 3.0, 3.0, 2.0, 2.0)},
            {6: -1.0},
            107,
            -2.0,
        ),
        ({}, {103: 1.0}, 103, 5.0),
    ],
    ids=["odd-joint", "even-joint", "own-limit", "node-keyed"],
)
def test_command_is_scaled_and_signed_per_joint(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    overrides: dict[str, Any],
    command: dict[int, float],
    node: int,
    wire_angle: float,
) -> None:
    """U becomes u * max_angle_deg[i] * joint_signs[i] degrees on the wire.

    Keys are positions 0..6 or, when every key is a joint node, nodes.
    The setpoint ramps there, so the angle it settles on is checked, down
    to the exact frame bytes.
    """
    actuator = make_actuator(**overrides)

    actuator.apply(command)

    _wait_until(
        lambda: _settled_on(firmware, node, wire_angle),
        f"node {node} to settle on {wire_angle} deg",
    )
    frame = next(
        f
        for f in reversed(firmware.writes)
        if f.id == arbitration_id(MessageType.COMMAND, node)
    )
    assert (
        bytes(frame.data) == Kstx06PlusSetAngleCommand(wire_angle).to_bytes()
    ), f"Node {node} got the wrong _SA_ bytes {bytes(frame.data)!r}"


def test_a_run_with_no_joint_signs_turns_every_joint_the_foils_way(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A run's config need not set joint_signs, and cannot then get them wrong.

    +2 deg in the foil's frame is +2 deg on joint 101's own sensor and -2
    deg on joint 102's: odd joints are mounted +1, even joints -1.
    """
    actuator = make_actuator(joint_signs=None)

    actuator.apply({0: 0.4, 1: 0.4})

    _wait_until(
        lambda: _settled_on(firmware, 101, 2.0)
        and _settled_on(firmware, 102, -2.0),
        "joint 101 to settle on +2 deg and joint 102 on -2 deg, on the wire",
    )


def test_unlisted_joints_keep_their_targets(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A command naming some joints leaves the others' targets unchanged.

    Joints never commanded keep holding the angle they were activated at.
    """
    actuator = make_actuator()

    actuator.apply({0: 0.4})
    actuator.apply({1: 0.6})

    _wait_until(
        lambda: _settled_on(firmware, 101, 2.0)
        and _settled_on(firmware, 102, -3.0),
        "joint 101 to settle on its earlier target, and 102 on its own",
    )
    assert all(
        set(firmware.setpoints[n]) == {0.0} for n in NODES[2:]
    ), "Joints never commanded must keep holding where they stood"


def test_setpoints_ramp_within_each_joints_own_limits(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Each joint's setpoints move within that joint's dynamic limits.

    Joint 101 gets tighter limits than joint 102, and joint 102 twice the
    move. Moving together, 101 still has the most to do and sets the pace,
    reaching its own lower velocity limit; 102 goes twice as fast, faster
    than 101 may, within its own limits; and both land together.
    """
    tight_velocity, tight_acceleration = 5.0, 20.0
    actuator = make_actuator(
        max_velocity_deg_s=(tight_velocity,)
        + (JOINT_VELOCITY_LIMIT_DEG_S,) * 6,
        max_acceleration_deg_s2=(tight_acceleration,)
        + (JOINT_ACCELERATION_LIMIT_DEG_S2,) * 6,
    )

    actuator.apply({0: 0.5, 1: 1.0})

    _wait_until(
        lambda: _settled_on(firmware, 101, 2.5)
        and _settled_on(firmware, 102, -5.0),
        "both joints to settle on their targets",
    )
    landed = {
        node: next(
            i
            for i, angle in enumerate(firmware.setpoints[node])
            if angle == pytest.approx(target)
        )
        for node, target in ((101, 2.5), (102, -5.0))
    }
    assert (
        landed[101] == landed[102]
    ), f"Joints 101 and 102 must land on the same tick, got {landed}"
    peaks = {}
    for node, v_max, a_max in (
        (101, tight_velocity, tight_acceleration),
        (102, JOINT_VELOCITY_LIMIT_DEG_S, JOINT_ACCELERATION_LIMIT_DEG_S2),
    ):
        # From the measured 0 deg, at rest; float32 rounding on the wire
        # is far below the slack allowed.
        path = np.array([0.0, *firmware.setpoints[node]])
        velocities = np.diff(path) / SETPOINT_PERIOD_S
        accelerations = np.diff(velocities, prepend=0.0) / SETPOINT_PERIOD_S
        assert (
            np.max(np.abs(velocities)) <= v_max + 1e-3
        ), f"Joint {node}'s setpoints moved faster than its velocity limit"
        assert (
            np.max(np.abs(accelerations)) <= a_max + 0.1
        ), f"Joint {node}'s setpoints changed speed faster than a_max allows"
        peaks[node] = np.max(np.abs(velocities))
    assert peaks[101] == pytest.approx(
        tight_velocity, abs=0.05
    ), "Joint 101 must move at its own velocity limit, not another's"
    assert (
        peaks[102] > tight_velocity + 1.0
    ), "Joint 102 must not be held to joint 101's tighter limits"


def test_setpoints_start_from_the_measured_angle(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """The first move starts one step from where the joint is, not a jump.

    The joint rests at 3 deg when the driver starts; commanded to 0 deg,
    its first setpoint off the hold must still be next to 3 deg.
    """
    firmware.joints[101].angle_deg = 3.0
    actuator = make_actuator()

    actuator.apply({0: 0.0})

    _wait_until(
        lambda: any(a != 3.0 for a in firmware.setpoints[101]),
        "joint 101 to start moving",
    )
    first = next(a for a in firmware.setpoints[101] if a != 3.0)
    one_step = JOINT_ACCELERATION_LIMIT_DEG_S2 * SETPOINT_PERIOD_S**2
    assert (
        abs(first - 3.0) <= one_step + 1e-6
    ), f"The first move must start from the measured 3 deg, got {first}"


@pytest.mark.parametrize(
    "command",
    [{7: 0.5}, {-1: 0.5}, {108: 0.5}, {0: 0.1, 101: 0.2}],
    ids=[
        "eighth-position",
        "negative-position",
        "load-cell-node",
        "mixed-keys",
    ],
)
def test_command_for_a_missing_joint_raises(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    command: dict[int, float],
) -> None:
    """A key naming no joint is an error, and nothing in the command is sent.

    It means the agent and the config disagree on the joints; raising
    leads to fatal() instead of a silently ignored value.
    """
    actuator = make_actuator()

    with pytest.raises(ValueError, match="names no joint"):
        actuator.apply(command)

    time.sleep(_QUIET_WINDOW_S)
    assert all(
        set(firmware.setpoints[n]) == {0.0} for n in NODES
    ), "A rejected command must not be partly applied"


# --------------------------------------------------------------------- #
# wait=True
# --------------------------------------------------------------------- #
def test_wait_returns_once_joints_reach_their_targets(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    spy_logger: MagicMock,
) -> None:
    """apply(wait=True) returns because every joint reached its target."""
    actuator = make_actuator()

    actuator.apply({i: 0.5 for i in range(len(NODES))}, wait=True)

    assert actuator.get_feedback() == pytest.approx(
        np.full(len(NODES), 2.5), abs=0.25
    ), "After wait=True every joint must be at its target"
    assert "timed out" not in _warnings(
        spy_logger
    ), "wait=True must return via the reached condition, not the timeout"


def test_wait_times_out_without_raising(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    spy_logger: MagicMock,
) -> None:
    """A stuck joint bounds wait=True by wait_timeout_s; it logs, not raises."""
    firmware.joints[104].follows = False
    actuator = make_actuator(wait_timeout_s=_SHORT_TIMEOUT_S)

    actuator.apply({3: 1.0}, wait=True)

    assert "timed out" in _warnings(
        spy_logger
    ), "The bounded wait must log its timeout instead of raising"


# --------------------------------------------------------------------- #
# Feedback
# --------------------------------------------------------------------- #
def test_feedback_is_geometric_degrees_per_joint(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Telemetry is multiplied by each joint's sign: one angle per joint."""
    actuator = make_actuator()
    firmware.joints[101].angle_deg = 3.0
    firmware.joints[102].angle_deg = 2.0

    firmware.tick()
    firmware.wait_all_handled()
    feedback = actuator.get_feedback()

    assert feedback.shape == (
        len(NODES),
    ), f"Feedback must have one angle per joint, got {feedback.shape}"
    assert feedback[0] == pytest.approx(
        3.0
    ), "An odd joint's angle must be reported as it is"
    assert feedback[1] == pytest.approx(
        -2.0
    ), "An even joint's angle must be reported with its sign applied"


def test_feedback_goes_stale_to_nan(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A joint unheard for feedback_stale_after_s reads NaN, not its last angle.

    The driver's clock is replaced by one the test advances, so the
    outcome does not depend on scheduler timing.
    """
    actuator = make_actuator(feedback_stale_after_s=_STALE_WINDOW_S)
    clock = [time.perf_counter()]
    monkeypatch.setattr(f"{_DRIVER}.time.perf_counter", lambda: clock[0])

    firmware.tick()
    firmware.wait_all_handled()
    assert not np.any(
        np.isnan(actuator.get_feedback())
    ), "Fresh telemetry must be reported before it can go stale"

    clock[0] += _PAST_STALE_JUMP_S
    assert np.all(
        np.isnan(actuator.get_feedback())
    ), "Telemetry older than the staleness window must be reported as NaN"


@pytest.mark.parametrize(
    "frame",
    [
        FakeFrame(
            id_=arbitration_id(MessageType.TELEMETRY, 108),
            data=struct.pack("<ff", -62.4, 10.0),
            dlc=8,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.COMMAND, 108),
            data=b"_T_",
            dlc=3,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.COMMAND, 200),
            data=bytes(1),
            dlc=1,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.TELEMETRY, 101),
            data=b"_IF_" + struct.pack("<f", 120.0),
            dlc=8,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.TELEMETRY, 101),
            data=b"_TP_" + struct.pack("<H", 2048),
            dlc=6,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.REPLY, 108),
            data=Kstx06PlusReply.E1.value,
            dlc=4,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.TELEMETRY, 101),
            data=b"_AA_" + bytes(2),
            dlc=6,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.REPLY, 101),
            data=b"_E4_",
            dlc=4,
            flags=EXT,
        ),
        FakeFrame(id_=0x141, data=bytes([0xA2] + [0] * 7), dlc=8),
    ],
    ids=[
        "load-cell-telemetry",
        "load-cell-tare-command",
        "command-to-an-unknown-node",
        "current-telemetry",
        "raw-adc-telemetry",
        "load-cell-refusal",
        "truncated-angle",
        "unknown-reply",
        "myactuator-frame",
    ],
)
def test_other_frames_never_touch_feedback_or_faults(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    frame: FakeFrame,
) -> None:
    """Frames that are not this foil's _AA_ or replies change nothing.

    The bus is shared with the load cell (node 108) and other drivers, so
    the driver must ignore their frames. That includes the commands the
    load cell's driver sends: they go to another node, so they are not
    another sender commanding a joint.
    """
    actuator = make_actuator()
    firmware.joints[101].angle_deg = 1.0
    firmware.tick()

    firmware.push(frame)
    firmware.wait_all_handled()

    assert actuator.get_feedback()[0] == pytest.approx(
        1.0
    ), "A foreign frame must not change a joint's angle"
    # Raises if the frame was mistaken for one of this foil's faults.
    actuator.apply({0: 0.0})


def test_rx_survives_a_read_error(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A real bus error is logged and the RX thread keeps decoding."""
    actuator = make_actuator()

    firmware.raise_once(RuntimeError("canERR_HARDWARE"))
    firmware.wait_errors_handled(1)
    firmware.joints[102].angle_deg = -4.0
    firmware.tick()
    firmware.wait_all_handled()

    assert actuator.get_feedback()[1] == pytest.approx(
        4.0
    ), "The RX thread must survive a read error and decode later frames"


# --------------------------------------------------------------------- #
# Faults
# --------------------------------------------------------------------- #
def test_over_current_trip_latches_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """After _OC_ every apply() raises, so the controller reaches fatal().

    The latch holds: the trip is reported once by the firmware, so the
    driver must not forget it after the first failed command.
    """
    actuator = make_actuator()

    firmware.reply(103, Kstx06PlusReply.OC)
    firmware.wait_all_handled()

    for _ in range(2):
        with pytest.raises(
            RuntimeError, match="103 reported an over-current trip"
        ):
            actuator.apply({0: 0.0})


def test_refused_setpoint_latches_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint answering setpoints with _E1_ is ignoring them: a fault."""
    # The fault sends every joint home; a joint that cannot get there
    # holds that stop for the wait timeout, kept short here.
    actuator = make_actuator(wait_timeout_s=_SHORT_TIMEOUT_S)
    firmware.joints[102].active = False

    actuator.apply({1: 0.5})
    _wait_until(
        lambda: (102, Kstx06PlusReply.E1) in firmware.replies,
        "joint 102 to refuse a setpoint",
    )
    firmware.wait_all_handled()

    with pytest.raises(RuntimeError, match="102 refused a command"):
        actuator.apply({1: 0.5})


def test_sensor_absent_reply_is_not_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """_E0_ only means a sensor is missing; commands keep working."""
    actuator = make_actuator()

    firmware.reply(101, Kstx06PlusReply.E0)
    firmware.wait_all_handled()

    actuator.apply({0: 0.0})


def test_feedback_still_reads_after_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A latched fault blocks commands, not the angles being reported."""
    actuator = make_actuator()
    firmware.reply(103, Kstx06PlusReply.OC)
    _wait_until(lambda: _all_inactive(firmware), "the fault to brake the foil")
    firmware.joints[101].angle_deg = 2.0

    firmware.tick()
    firmware.wait_all_handled()

    assert actuator.get_feedback()[0] == pytest.approx(
        2.0
    ), "Feedback must keep updating after a fault"


@pytest.mark.parametrize(
    "fault",
    [
        lambda firmware: firmware.reply(103, Kstx06PlusReply.OC),
        lambda firmware: firmware.command_from_another_sender(
            104, Kstx06PlusHeartbeatCommand().to_bytes()
        ),
    ],
    ids=["over-current", "another-sender"],
)
def test_a_fault_sends_every_joint_home_then_brakes_it_at_once(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    fault: Callable[[FakeKstx06PlusBus], None],
) -> None:
    """A latched fault ends the run, so the foil does not wait for that.

    With no stop() called, every joint ramps to 0 deg, then _DIAG_ brakes
    it, as stop() does, rather than holding its pose until the run's
    processes are torn down.
    """
    actuator = make_actuator()
    actuator.apply({i: 0.5 for i in range(len(NODES))}, wait=True)
    start = len(firmware.writes)

    fault(firmware)
    _wait_until(lambda: _all_inactive(firmware), "the fault to brake the foil")

    tail = _commands(firmware, start)
    names = [name for _, name in tail]
    first_diag = names.index("_DIAG_")
    assert "_SA_" not in names[first_diag:], "No setpoint may follow _DIAG_"
    assert [n for n, name in tail if name == "_DIAG_"] == list(
        NODES
    ), "The fault must brake every joint, once"
    assert all(
        firmware.setpoints[n][-1] == 0.0 for n in NODES
    ), "Every joint must go home before it is braked"


def test_after_a_fault_stop_a_later_stop_or_close_sends_nothing(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """The run's own stop() and close() find the foil already braked."""
    actuator = make_actuator()
    firmware.reply(103, Kstx06PlusReply.OC)
    _wait_until(lambda: _all_inactive(firmware), "the fault to brake the foil")
    written = len(firmware.writes)

    actuator.stop()
    actuator.close()

    assert (
        len(firmware.writes) == written
    ), f"Nothing more may be sent, got {_commands(firmware, written)}"


def test_the_feedback_never_carries_the_trips(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Carrying on through a trip, the feedback is still the 7 angles alone."""
    actuator = make_actuator(on_overcurrent="continue")

    firmware.reply(103, Kstx06PlusReply.OC)
    firmware.tick()
    firmware.wait_all_handled()

    feedback = actuator.get_feedback()
    assert feedback.shape == (
        len(NODES),
    ), f"Feedback must have one angle per joint, got {feedback}"


def test_carrying_on_logs_and_counts_an_over_current_trip(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    spy_logger: MagicMock,
) -> None:
    """on_overcurrent continue: commands keep working, the joints active.

    The joint's firmware brakes it until it cools, then it servos again by
    itself, so the driver only logs the trip and counts it toward the cap.
    """
    actuator = make_actuator(on_overcurrent="continue")

    firmware.reply(103, Kstx06PlusReply.OC)
    firmware.reply(103, Kstx06PlusReply.OC)
    firmware.wait_all_handled()

    actuator.apply({0: 0.5})
    assert not _all_inactive(firmware), "Carrying on must not brake the foil"
    logged = _warnings(spy_logger)
    assert "joint node 103" in logged, f"The trip must name its joint: {logged}"
    assert (
        "2 of 3" in logged
    ), f"The trip must be logged with its count: {logged}"


def test_a_joint_tripping_more_than_allowed_is_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """The trip past the cap stops the run: home, brake, every apply raises."""
    actuator = make_actuator(on_overcurrent="continue", max_overcurrent_trips=2)

    for _ in range(3):
        firmware.reply(103, Kstx06PlusReply.OC)
    _wait_until(lambda: _all_inactive(firmware), "the fault to brake the foil")

    with pytest.raises(
        RuntimeError, match="103 tripped over current 3 times, more than the 2"
    ):
        actuator.apply({0: 0.0})
    assert all(
        firmware.setpoints[n][-1] == 0.0 for n in NODES
    ), "Every joint must go home before it is braked"


def test_the_trip_cap_is_counted_per_joint(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """One trip each on two joints, with one allowed each, is no fault."""
    actuator = make_actuator(on_overcurrent="continue", max_overcurrent_trips=1)

    firmware.reply(103, Kstx06PlusReply.OC)
    firmware.reply(104, Kstx06PlusReply.OC)
    firmware.wait_all_handled()

    actuator.apply({0: 0.5})
    assert not _all_inactive(
        firmware
    ), "One trip each, within each joint's cap, must not brake the foil"


# --------------------------------------------------------------------- #
# Bus guard: the run lock and the watchdog
# --------------------------------------------------------------------- #
def test_the_driver_holds_the_run_lock_until_closed(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """While the joints are driven, no operator tool may use the channel."""
    actuator = make_actuator()

    with pytest.raises(
        CanBusBusyError, match="A FlowGames run is using CAN channel 0"
    ):
        CanBusLock(0, "operator").acquire()

    actuator.close()
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "Closing the driver must release the run lock"


def test_startup_refuses_while_an_operator_tool_holds_the_bus(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A run cannot start in the middle of a tool's session.

    The lock is taken before the channel opens, so nothing reaches the bus.
    """
    with (
        CanBusLock(0, "operator"),
        pytest.raises(
            CanBusBusyError, match="An operator tool is using CAN channel 0"
        ),
    ):
        make_actuator()

    assert firmware.writes == [], "A refused run must send nothing"
    assert not firmware.bus_on, "A refused run must not go bus-on"


def test_a_failed_startup_releases_the_run_lock(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A startup that fails leaves the channel free for a tool."""
    firmware.joints[105].streams = False

    with pytest.raises(RuntimeError, match="No _AA_ telemetry"):
        make_actuator(startup_timeout_s=_SHORT_TIMEOUT_S)

    with CanBusLock(0, "operator") as tool:
        assert tool.held, "A failed startup must release the run lock"


def test_a_channel_that_will_not_open_releases_the_run_lock(
    firmware: FakeKstx06PlusBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrong channel index, say, leaves no lock behind."""

    def _refuse(*_: Any, **__: Any) -> FakeChannel:
        raise RuntimeError("canERR_NOTFOUND")

    monkeypatch.setattr(f"{_DRIVER}._canlib_module.openChannel", _refuse)

    with pytest.raises(RuntimeError, match="canERR_NOTFOUND"):
        ActuatorKstx06Plus(_config())

    with CanBusLock(0, "operator") as tool:
        assert tool.held, "A channel that did not open must release the lock"


def test_the_run_lock_is_on_the_configured_channel(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A run on channel 1 locks channel 1 and leaves channel 0 free."""
    make_actuator(channel=1)

    with pytest.raises(CanBusBusyError, match="CAN channel 1"):
        CanBusLock(1, "operator").acquire()
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "Another channel must stay free"


def test_the_operator_tool_drives_the_joints_under_the_operator_lock(
    firmware: FakeKstx06PlusBus,
) -> None:
    """With the operator role, a run is refused as by any operator tool.

    The KSTX06plus operator tool moves joints through this driver, so the
    driver must hold the bus as a tool, which a run's start reports as
    such; closing the driver frees it.
    """
    with (
        ActuatorKstx06Plus(_config(), lock_role="operator"),
        pytest.raises(
            CanBusBusyError, match="An operator tool is using CAN channel 0"
        ),
    ):
        CanBusLock(0, "run").acquire()

    with CanBusLock(0, "run") as run:
        assert run.held, "Closing the tool's driver must release its lock"


def test_the_operator_tool_cannot_drive_the_joints_during_a_run(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The tool is refused while a run holds the bus; nothing is sent."""
    with (
        CanBusLock(0, "run"),
        pytest.raises(
            CanBusBusyError, match="A FlowGames run is using CAN channel 0"
        ),
    ):
        ActuatorKstx06Plus(_config(), lock_role="operator")

    assert firmware.writes == [], "A refused tool must send nothing"
    assert not firmware.bus_on, "A refused tool must not go bus-on"


@pytest.mark.parametrize(
    ("payload", "tag"),
    [
        (Kstx06PlusSetAngleCommand(2.0).to_bytes(), "_SA_"),
        (Kstx06PlusDiagnosticCommand().to_bytes(), "_DIAG_"),
        (Kstx06PlusHeartbeatCommand().to_bytes(), "_HS_"),
        (Kstx06PlusActivateCommand().to_bytes(), "_ACTIVE_"),
    ],
    ids=["setpoint", "diag", "heartbeat", "activate"],
)
def test_another_senders_command_to_a_joint_latches_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    payload: bytes,
    tag: str,
) -> None:
    """A command to one of our joints that we did not send stops the run.

    The adapter never hands the driver its own frames (confirmed on the
    setup), so such a frame comes from another sender: a tool, or another
    machine on the bus. The fault names it, rather than blaming the joint
    for the refusals that follow.
    """
    # The fault sends every joint home; a joint that cannot get there
    # holds that stop for the wait timeout, kept short here.
    actuator = make_actuator(wait_timeout_s=_SHORT_TIMEOUT_S)

    firmware.command_from_another_sender(103, payload)
    firmware.wait_all_handled()

    for _ in range(2):
        with pytest.raises(
            RuntimeError, match=f"Another sender sent {tag} to joint node 103"
        ):
            actuator.apply({0: 0.0})


@pytest.mark.parametrize(
    ("payload", "tag"),
    [
        (Kstx06PlusDiagnosticCommand().to_bytes(), "_DIAG_"),
        (Kstx06PlusSetAngleCommand(2.0).to_bytes(), "_SA_"),
    ],
    ids=["diag", "setpoint"],
)
def test_another_senders_broadcast_command_latches_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    payload: bytes,
    tag: str,
) -> None:
    """A command to the broadcast address stops the run too.

    Every joint obeys address 255 as well as its own, so a broadcast
    _DIAG_ switches the whole foil off and a broadcast _SA_ moves every
    joint at once.
    """
    # The fault sends every joint home; a joint that cannot get there
    # holds that stop for the wait timeout, kept short here.
    actuator = make_actuator(wait_timeout_s=_SHORT_TIMEOUT_S)

    firmware.command_from_another_sender(BROADCAST_NODE, payload)
    firmware.wait_all_handled()

    with pytest.raises(
        RuntimeError,
        match=f"Another sender sent {tag} to the broadcast address 255",
    ):
        actuator.apply({0: 0.0})


def test_the_first_command_from_another_sender_is_the_one_reported(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Later commands and refusals keep the first fault; no tag shows raw.

    The untagged command is also refused with _E1_ by its joint, which
    must not replace the fault that explains it.
    """
    # The fault sends every joint home; a joint that cannot get there
    # holds that stop for the wait timeout, kept short here.
    actuator = make_actuator(wait_timeout_s=_SHORT_TIMEOUT_S)

    firmware.command_from_another_sender(105, bytes([0x07]))
    firmware.command_from_another_sender(
        103, Kstx06PlusDiagnosticCommand().to_bytes()
    )
    firmware.wait_all_handled()

    with pytest.raises(
        RuntimeError,
        match=re.escape("Another sender sent b'\\x07' to joint node 105"),
    ):
        actuator.apply({0: 0.0})


@pytest.mark.parametrize(
    ("node", "recipient"),
    [(104, "joint node 104"), (BROADCAST_NODE, "the broadcast address 255")],
    ids=["one-joint", "broadcast"],
)
def test_another_senders_command_during_startup_fails_it(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    node: int,
    recipient: str,
) -> None:
    """A command heard while the driver starts fails the startup.

    Every joint is left in DIAG mode and the channel is released, as for
    any failed startup.
    """
    firmware.command_from_another_sender(
        node, Kstx06PlusDiagnosticCommand().to_bytes()
    )

    with pytest.raises(
        RuntimeError, match=f"Another sender sent _DIAG_ to {recipient}"
    ):
        make_actuator()

    assert _all_inactive(
        firmware
    ), "A failed startup must leave every joint in DIAG mode"
    assert (
        firmware.close_calls == 1
    ), "A failed startup must release the channel it opened"


# --------------------------------------------------------------------- #
# Mode
# --------------------------------------------------------------------- #
def test_set_mode_accepts_position(
    make_actuator: Callable[..., ActuatorKstx06Plus],
) -> None:
    """The one supported mode is accepted without complaint."""
    actuator = make_actuator()

    actuator.set_mode("position")

    assert (
        actuator.mode == "position"
    ), f"The one supported mode must be kept, got {actuator.mode}"


@pytest.mark.parametrize("mode", ["speed", "current"])
def test_set_mode_rejects_every_other_mode(
    make_actuator: Callable[..., ActuatorKstx06Plus], mode: ActuationMode
) -> None:
    """Another mode is refused, not silently ignored."""
    actuator = make_actuator()

    with pytest.raises(ValueError, match="only supports 'position'"):
        actuator.set_mode(mode)


# --------------------------------------------------------------------- #
# Stop and close
# --------------------------------------------------------------------- #
def test_stop_returns_to_neutral_then_deactivates_every_joint(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """stop() moves every joint to 0 deg, ends the stream, then sends _DIAG_.

    No setpoint may follow _DIAG_: a deactivated joint answers each one
    with _E1_.
    """
    actuator = make_actuator()
    actuator.apply({i: 0.5 for i in range(len(NODES))}, wait=True)
    start = len(firmware.writes)

    actuator.stop()

    tail = _commands(firmware, start)
    names = [name for _, name in tail]
    first_diag = names.index("_DIAG_")
    assert "_SA_" not in names[first_diag:], "No setpoint may follow _DIAG_"
    assert [n for n, name in tail if name == "_DIAG_"] == list(
        NODES
    ), "stop() must send _DIAG_ to every joint, once"
    assert all(
        firmware.setpoints[n][-1] == 0.0 for n in NODES
    ), "Every joint's last setpoint must be neutral"
    assert _all_inactive(firmware), "stop() must leave every joint in DIAG mode"


def test_stop_ends_the_setpoint_stream(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Nothing is written after stop() returns."""
    actuator = make_actuator()
    actuator.apply({0: 0.5})

    actuator.stop()
    written = len(firmware.writes)
    time.sleep(_QUIET_WINDOW_S)

    assert (
        len(firmware.writes) == written
    ), "The sender thread must not outlive stop()"


def test_stop_is_bounded_by_a_stuck_joint(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    spy_logger: MagicMock,
) -> None:
    """A joint that never reaches neutral still gets its _DIAG_."""
    firmware.joints[104].angle_deg = 3.0
    firmware.joints[104].follows = False
    actuator = make_actuator(wait_timeout_s=_SHORT_TIMEOUT_S)

    actuator.stop()

    assert _all_inactive(firmware), "stop() must deactivate a stuck joint too"
    assert "timed out" in _warnings(
        spy_logger
    ), "The neutral move timing out must be logged"


def test_stop_still_runs_after_a_fault(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A latched fault blocks apply(), never the shutdown."""
    actuator = make_actuator()
    firmware.reply(103, Kstx06PlusReply.OC)
    firmware.wait_all_handled()

    actuator.stop()

    assert _all_inactive(firmware), "stop() must still deactivate every joint"


def test_close_without_stop_deactivates_every_joint(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """close() alone sends _DIAG_ to every joint: the emergency stop.

    It also ends both threads and releases the channel exactly once.
    """
    actuator = make_actuator()
    actuator.apply({0: 0.5}, wait=True)
    threads = (actuator._rx_thread, actuator._tx_thread)

    actuator.close()

    assert _all_inactive(firmware), "close() must deactivate every joint"
    assert not any(
        thread.is_alive() for thread in threads
    ), "close() must end the RX and TX threads"
    assert (
        firmware.bus_off_calls == 1
    ), "close() must take the channel bus-off once"
    assert firmware.close_calls == 1, "close() must release the channel once"


def test_close_after_stop_sends_no_second_sweep(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """stop() already deactivated every joint; close() does not repeat it."""
    actuator = make_actuator()
    actuator.stop()
    diags = _commands(firmware).count((101, "_DIAG_"))

    actuator.close()

    assert (
        _commands(firmware).count((101, "_DIAG_")) == diags
    ), "close() after stop() must not send _DIAG_ again"


def test_close_is_idempotent(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """A second close() does nothing."""
    actuator = make_actuator()

    actuator.close()
    actuator.close()

    assert (
        firmware.close_calls == 1
    ), f"The channel must be released once, got {firmware.close_calls}"


def test_close_survives_a_dead_channel(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write failing during close() does not stop the channel's release."""
    actuator = make_actuator()

    def dead_write(frame: Any) -> None:
        raise RuntimeError("channel handle is gone")

    monkeypatch.setattr(firmware, "write", dead_write)

    actuator.close()

    assert (
        firmware.close_calls == 1
    ), "The channel must be released even when writes fail"


def test_context_manager_closes(firmware: FakeKstx06PlusBus) -> None:
    """The driver can be used in a with-block that closes it."""
    with ActuatorKstx06Plus(_config()) as actuator:
        assert (
            actuator._rx_thread.is_alive()
        ), "Inside the block the RX thread must be running"

    assert _all_inactive(
        firmware
    ), "Leaving the block must deactivate every joint"
    assert (
        firmware.close_calls == 1
    ), "Leaving the block must release the channel"


# --------------------------------------------------------------------- #
# Discovery and construction guards
# --------------------------------------------------------------------- #
def test_detect_port_is_empty() -> None:
    """The joints are reached by CAN channel, never by a port."""
    assert ActuatorKstx06Plus.detect_port() == [], "A CAN driver has no ports"


def test_detect_channel_lists_kvaser_channels_physical_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Channel discovery is the shared one, run on this driver's canlib.

    Channel 0 is virtual and channel 1 physical, so the physical one must
    be listed first: a caller taking the first entry gets the real bus.
    """
    canlib = FakeCanlib(FakeChannel())
    canlib.channel_caps = [VIRTUAL_CAP, 0]
    monkeypatch.setattr(f"{_DRIVER}._canlib_module", canlib)

    assert ActuatorKstx06Plus.detect_channel() == [
        "1",
        "0",
    ], "detect_channel must list the physical Kvaser channel first"


def test_init_without_canlib_raises_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the Kvaser driver the actuator refuses to be built."""
    monkeypatch.setattr(f"{_DRIVER}._canlib_module", None)

    with pytest.raises(ImportError, match="canlib"):
        ActuatorKstx06Plus(_config())


def test_init_rejects_a_non_position_mode(firmware: FakeKstx06PlusBus) -> None:
    """The driver checks the mode itself, not only through its config."""
    config = ActuatorConfig(
        name="foil", actuator_model="KSTX06plus", actuation_mode="speed"
    )

    with pytest.raises(ValueError, match="only supports 'position'"):
        ActuatorKstx06Plus(config)  # pyright: ignore[reportArgumentType]

    assert (
        not firmware.bus_on
    ), "A refused mode must be caught before the channel is opened"


# --------------------------------------------------------------------- #
# The soft wall
# --------------------------------------------------------------------- #
# Every joint bent the same way: link 7's tip at -47.65 mm.
_PAST_WALL = (9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0)
# Joints past 5 deg bending opposite ways: the tip at -7.9 mm.
_INSIDE_WALL = (8.0, -9.0, 9.0, -8.0, 7.0, -6.0, 5.0)


def _command(pose_deg: tuple[float, ...], limit_deg: float) -> dict[int, float]:
    """The normalized command for a pose, with joint limit ``limit_deg``."""
    return {i: angle / limit_deg for i, angle in enumerate(pose_deg)}


def _settled_on_pose(
    firmware: FakeKstx06PlusBus, pose_deg: tuple[float, ...] | np.ndarray
) -> bool:
    """Whether every joint settled on the pose, its mounting sign applied."""
    return all(
        _settled_on(firmware, node, angle * sign)
        for node, sign, angle in zip(NODES, SIGNS, pose_deg)
    )


def test_a_pose_past_the_wall_reaches_the_wire_scaled(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    spy_logger: MagicMock,
) -> None:
    """Scale all targets before applying mounting signs and sending them."""
    make_actuator(max_angle_deg=10.0, wall_limit_mm=25.0).apply(
        _command(_PAST_WALL, 10.0)
    )

    expected, _ = scale_into_wall(_PAST_WALL, 25.0)
    _wait_until(
        lambda: _settled_on_pose(firmware, expected),
        "every joint to settle on the pose scaled into the wall",
    )
    said = " ".join(str(c[0][0]) for c in spy_logger.info.call_args_list)
    assert (
        "Scaled target pose" in said
    ), f"The first scaled target must be logged: {said}"


def test_a_pose_inside_the_wall_is_sent_as_asked(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Joints past 5 deg bending opposite ways: no scaling needed."""
    make_actuator(max_angle_deg=10.0, wall_limit_mm=25.0).apply(
        _command(_INSIDE_WALL, 10.0)
    )

    _wait_until(
        lambda: _settled_on_pose(firmware, _INSIDE_WALL),
        "every joint to settle on the pose asked for",
    )


def test_disabled_tip_limit_leaves_targets_unchanged(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Disabling the tip limit leaves the requested pose unchanged."""
    make_actuator(wall_limit_mm=None).apply({i: 1.0 for i in range(len(NODES))})

    _wait_until(
        lambda: _settled_on_pose(firmware, (5.0,) * len(NODES)),
        "every joint to settle on +5 deg",
    )


def test_one_joints_command_past_the_wall_scales_the_others_too(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """Joint 1 alone pushed out: joints 2 and 3, not commanded, scale too.

    The tip depends on the whole pose, so the pose the wall scales is the
    command completed with the other joints' targets.
    """
    actuator = make_actuator(max_angle_deg=10.0, wall_limit_mm=25.0)
    first = (0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0)
    actuator.apply(_command(first, 10.0))
    _wait_until(lambda: _settled_on_pose(firmware, first), "the first pose")

    actuator.apply({0: 1.0})

    expected, factor = scale_into_wall((10.0, *first[1:]), 25.0)
    assert factor < 1.0, "The test needs joint 1 at 10 deg past the wall"
    _wait_until(
        lambda: _settled_on_pose(firmware, expected),
        "every joint, joints 2 and 3 included, to settle scaled",
    )


def test_wait_waits_for_the_scaled_pose(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    spy_logger: MagicMock,
) -> None:
    """apply(wait=True) returns once the joints reach the pose actually sent."""
    actuator = make_actuator(max_angle_deg=10.0, wall_limit_mm=25.0)

    actuator.apply(_command(_PAST_WALL, 10.0), wait=True)

    expected, _ = scale_into_wall(_PAST_WALL, 25.0)
    assert actuator.get_feedback()[: len(NODES)] == pytest.approx(
        expected, abs=0.25
    ), "After wait=True every joint must be at its scaled target"
    assert "timed out" not in _warnings(
        spy_logger
    ), "wait=True must return via the reached condition, not the timeout"


# An agent's step at 30 Hz.
_AGENT_PERIOD_S = 1 / 30
# Where Dreamer pushed on the setup at a 10 deg box, as a command: a pose
# past the wall, which every command, with its noise, is scaled into.
_PUSHING = np.array([0.8, 0.7, 0.5, -0.3, 0.5, 0.1, 0.6])
# A pose's tip from the float32 angles on the wire, past what the wall
# computes from float64 ones: well under a micrometre.
_WIRE_TIP_SLACK_MM = 1e-3


def _streamed_poses(firmware: FakeKstx06PlusBus) -> np.ndarray:
    """Every whole tick's streamed pose, in the foil's degrees, oldest first.

    Each tick sends every joint one setpoint, so a joint's k-th setpoint
    belongs with every other joint's k-th; a tick still being sent is left
    out.
    """
    sent = [list(firmware.setpoints[node]) for node in NODES]
    ticks = min(len(setpoints) for setpoints in sent)
    return np.array(
        [
            [setpoints[tick] * sign for setpoints, sign in zip(sent, SIGNS)]
            for tick in range(ticks)
        ]
    )


def _tips_mm(poses: np.ndarray) -> np.ndarray:
    """How far link 7's tip is from the centreline in each pose, mm."""
    return np.abs(link_tip_mm(poses)[:, 1])


def test_the_joints_move_together(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
) -> None:
    """From the hold at 0, every pose streamed is on the line to the target.

    Every joint has done the same share of its move at each tick, rather
    than the joints with less to do arriving first.
    """
    actuator = make_actuator(max_angle_deg=10.0, wall_limit_mm=25.0)

    actuator.apply(_command(_INSIDE_WALL, 10.0), wait=True)

    shares = _streamed_poses(firmware) / np.array(_INSIDE_WALL)
    spread = float(np.max(np.ptp(shares, axis=1)))
    assert (
        spread <= 1e-4
    ), f"The joints have done different shares of their moves, by {spread}"


@pytest.mark.parametrize("wall_violation", ["scale", "project"])
def test_poses_changing_every_step_never_stream_the_tip_past_the_wall(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    wall_violation: str,
) -> None:
    """An agent pushing past the wall at 30 Hz, in a 10 deg box: never past.

    Noisy poses round one past the wall, as Dreamer sent on the setup: the
    joints chase targets they never reach. Every target is scaled into the
    wall, and so must every pose streamed on the way be.
    """
    actuator = make_actuator(
        max_angle_deg=10.0, wall_limit_mm=25.0, wall_violation=wall_violation
    )
    rng = np.random.default_rng(0)

    for _ in range(60):
        command = np.clip(_PUSHING + rng.normal(0.0, 0.4, len(NODES)), -1, 1)
        actuator.apply({i: float(u) for i, u in enumerate(command)})
        time.sleep(_AGENT_PERIOD_S)

    tips = _tips_mm(_streamed_poses(firmware))
    assert len(tips) > 100, f"Expected a pose per tick, got {len(tips)}"
    assert tips.max() <= 25.0 + _WIRE_TIP_SLACK_MM, (
        f"Link 7's tip reached {tips.max():.2f} mm, past the 25 mm wall, on "
        f"{np.mean(tips > 25.0):.0%} of the poses streamed"
    )


def test_a_pose_past_the_wall_in_the_joints_motion_is_never_streamed(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    firmware: FakeKstx06PlusBus,
    spy_logger: MagicMock,
) -> None:
    """Each tick's pose is guarded too, not only each command's target.

    Here the targets are set past the wall directly, as the joints' own
    motion between targets can carry a pose: every tick streams the pose
    scaled into the wall instead, the joints settle there, and the first
    pose held back is said once.
    """
    actuator = make_actuator(max_angle_deg=10.0, wall_limit_mm=25.0)
    expected, _ = scale_into_wall(_PAST_WALL, 25.0)

    with actuator._state:
        actuator._targets.update(
            {
                node: angle * sign
                for node, sign, angle in zip(NODES, SIGNS, _PAST_WALL)
            }
        )
    _wait_until(
        lambda: _settled_on_pose(firmware, expected),
        "every joint to settle on the pose scaled into the wall",
    )

    tips = _tips_mm(_streamed_poses(firmware))
    assert (
        tips.max() <= 25.0 + _WIRE_TIP_SLACK_MM
    ), f"Link 7's tip was streamed at {tips.max():.2f} mm, past the wall"
    said = [str(c[0][0]) for c in spy_logger.info.call_args_list]
    held = [line for line in said if "setpoint" in line]
    assert len(held) == 1, f"The first pose held back is said once: {said}"


@pytest.mark.parametrize("node_keys", [False, True])
@pytest.mark.parametrize("mapping_mode", ["sequential", "centered"])
def test_mapped_controls_use_geometric_order_and_preserve_targets(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    node_keys: bool,
    mapping_mode: str,
) -> None:
    """Reordered command nodes and mounting signs preserve the same pose."""
    nodes = (105, 101, 107, 103, 104, 106, 102)
    options = (
        {
            "action_center_deg": (0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8),
            "action_radius_deg": (0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5),
        }
        if mapping_mode == "centered"
        else {}
    )
    limits = (6.0, 10.0, 5.0, 8.0, 7.0, 4.0, 9.0)
    actuator = make_actuator(
        joint_nodes=nodes,
        joint_signs=None,
        max_angle_deg=limits,
        wall_limit_mm=12.0,
        action_mapping=mapping_mode,
        **options,
    )
    by_node: dict[int, float] = dict(
        zip(nodes, [1.0, 0.8, -1.0, 0.4, -0.5, 0.2, 0.7], strict=True)
    )
    command = (
        by_node
        if node_keys
        else {i: by_node[node] for i, node in enumerate(nodes)}
    )
    mapper = JointActionMap(
        [limits[nodes.index(node)] for node in NODES],
        action_mapping=mapping_mode,
        **options,
        wall_limit_mm=12.0,
    )
    expected = mapper.decode([by_node[node] for node in NODES])
    actuator.apply(command)
    np.testing.assert_allclose(
        [actuator._targets[node] * actuator._signs[node] for node in NODES],
        expected,
        atol=1e-10,
    )
    before = np.array(
        [actuator._targets[node] * actuator._signs[node] for node in NODES]
    )
    with pytest.raises(ValueError, match="every foil joint"):
        actuator.apply({nodes[0]: 0.2})
    np.testing.assert_array_equal(
        [actuator._targets[node] * actuator._signs[node] for node in NODES],
        before,
    )
    actuator.apply(dict.fromkeys(nodes, 0.0))
    np.testing.assert_allclose(
        [actuator._targets[node] * actuator._signs[node] for node in NODES],
        options.get("action_center_deg", 0),
        atol=1e-12,
    )


@pytest.mark.parametrize("nodes", [NODES, tuple(reversed(NODES))])
@pytest.mark.parametrize("method", ["scale", "project"])
def test_centered_wall_correction_keeps_hardware_targets_local(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    nodes: tuple[int, ...],
    method: str,
) -> None:
    """Target correction respects the local box and frozen geometric joints."""
    center = np.array([3.0, -2.0, 3.0, -2.0, 3.0, -2.0, 3.0])
    radius = np.array([0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    clearance = abs(float(link_tip_mm(center)[1])) + 0.1
    actuator = make_actuator(
        joint_nodes=nodes,
        joint_signs=None,
        action_mapping="centered",
        action_center_deg=tuple(center),
        action_radius_deg=tuple(radius),
        wall_limit_mm=clearance,
        wall_violation=method,
    )
    actuator.apply(dict.fromkeys(nodes, 1.0), wait=True)
    targets = np.array(
        [actuator._targets[n] * s for n, s in zip(NODES, SIGNS, strict=True)]
    )
    assert np.all(np.abs(targets - center) <= radius), "Stay in the local box"
    assert abs(link_tip_mm(targets)[1]) <= clearance, "Respect the wall"
    assert targets[1] == center[1], "Keep the frozen joint at its center"
    assert not np.allclose(targets, center + radius), "Exercise wall correction"
    actuator.apply(dict.fromkeys(nodes, 0.0), wait=True)
    np.testing.assert_allclose(
        actuator.get_feedback(),
        [center[NODES.index(n)] for n in nodes],
        atol=0.25,
    )


@pytest.mark.parametrize("nodes", [NODES, tuple(reversed(NODES))])
def test_projection_uses_joint_limits_and_mounting_signs_in_joint_order(
    make_actuator: Callable[..., ActuatorKstx06Plus], nodes: tuple[int, ...]
) -> None:
    """Wire order must not change the geometric projection or its bounds."""
    limits = np.array([3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    by_node: dict[int, float] = dict(zip(NODES, limits, strict=True))
    actuator = make_actuator(
        joint_nodes=nodes,
        max_angle_deg=tuple(by_node[n] for n in nodes),
        wall_violation="project",
        wall_limit_mm=25.0,
    )

    actuator.apply(dict.fromkeys(nodes, 1.0), wait=True)

    expected = project_into_wall(limits, 25.0, limits)
    geometric_targets = [
        actuator._targets[n] * sign for n, sign in zip(NODES, SIGNS)
    ]
    np.testing.assert_allclose(geometric_targets, expected)
    by_node = dict(zip(NODES, expected, strict=True))
    np.testing.assert_allclose(
        actuator.get_feedback(), [by_node[n] for n in nodes], atol=0.25
    )


def test_partial_command_projects_the_complete_pose(
    make_actuator: Callable[..., ActuatorKstx06Plus],
) -> None:
    """Projection of a partial command can adjust uncommanded joints."""
    actuator = make_actuator(
        max_angle_deg=10.0, wall_violation="project", wall_limit_mm=25.0
    )
    first = (0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0)
    actuator.apply(_command(first, 10.0), wait=True)

    actuator.apply({0: 1.0}, wait=True)

    expected = project_into_wall((10.0, *first[1:]), 25.0, np.full(7, 10.0))
    np.testing.assert_allclose(actuator.get_feedback(), expected, atol=0.25)
    assert (
        expected[1] != first[1]
    ), "The other joints must participate in projection"


def test_projection_failure_scales_the_complete_hardware_target(
    make_actuator: Callable[..., ActuatorKstx06Plus],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed solve applies a scaled partial pose and waits for it."""
    actuator = make_actuator(
        max_angle_deg=10.0, wall_violation="project", wall_limit_mm=25.0
    )
    first = (0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0)
    actuator.apply(_command(first, 10.0), wait=True)
    monkeypatch.setattr(
        wall_module,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(
            success=False, x=np.zeros(7), message="iteration limit"
        ),
    )

    actuator.apply({0: 1.0}, wait=True)

    expected, factor = scale_into_wall((10.0, *first[1:]), 25.0)
    assert factor < 1.0, "The complete pose must need scaling"
    geometric_targets = [
        actuator._targets[n] * sign for n, sign in zip(NODES, SIGNS)
    ]
    np.testing.assert_allclose(geometric_targets, expected, atol=1e-6)
    np.testing.assert_allclose(actuator.get_feedback(), expected, atol=0.25)

    actuator.apply(dict.fromkeys(NODES, 0.0), wait=True)
    np.testing.assert_allclose(actuator.get_feedback(), np.zeros(7), atol=0.25)

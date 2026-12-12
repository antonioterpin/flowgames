"""Simulated foil motion, target scaling and geometry publication.

Check joint limits, waits and shutdown, plus geometry updates through an
in-process water channel. Clearance checks share the hardware constraint.
The joints move together, and no streamed pose takes the tip past the wall.
The twin holds exactly the commands predicted to be held unchanged.
"""

import time
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from flowgames import settings
from flowgames.actuation.kstx06plus import wall as wall_module
from flowgames.actuation.kstx06plus.actions import (
    JointActionMap,
    held_unchanged,
    target_poses_deg,
)
from flowgames.actuation.kstx06plus.config import (
    JOINT_ACCELERATION_LIMIT_DEG_S2,
    JOINT_VELOCITY_LIMIT_DEG_S,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.kstx06plus.sim.actuator import (
    ActuatorSimKstx06Plus,
    shape_payload,
)
from flowgames.actuation.kstx06plus.sim.foil import foil_shape, link_tip_mm
from flowgames.actuation.kstx06plus.timing import SETPOINT_PERIOD_S
from flowgames.actuation.kstx06plus.wall import (
    project_into_wall,
    scale_into_wall,
)
from flowgames.sim_water_channel.rpc import ChannelStateServer

NODES = (101, 102, 103, 104, 105, 106, 107)
SIGNS = (1, -1, 1, -1, 1, -1, 1)
_NAME = "foil"
# Long enough for several ticks, to show that nothing was pushed.
_QUIET_WINDOW_S = 5 * SETPOINT_PERIOD_S
_PAYLOAD_KEYS = {"joint_angles_deg", "chord_m", "span_m", "coordinates"}


def _config(**overrides: Any) -> ActuatorConfigKstx06Plus:
    """A valid seven-joint config, with per-test overrides."""
    values: dict[str, Any] = {
        "name": _NAME,
        "actuator_model": "KSTX06plus",
        "joint_nodes": NODES,
        "joint_signs": SIGNS,
    }
    values.update(overrides)
    return ActuatorConfigKstx06Plus(**values)


@pytest.mark.parametrize("correction", [None, "scale", "project"])
def test_offset_and_clipping_precede_unchanged_wall_correction(
    make_twin: Callable[..., ActuatorSimKstx06Plus], correction: str | None
) -> None:
    """The twin applies the same fixed offset and per-joint caps as hardware."""
    twin = make_twin(
        offset_deg=[2, -1, 0, 0, 0, 0, 0],
        max_displacement_deg=[0.5, 0, 1, 1, 1, 1, 1],
        wall_limit_mm=2.0 if correction else None,
        wall_violation=correction or "scale",
    )
    expected = np.array([2.5, -1, 1, 1, 1, 1, 1])
    if correction == "scale":
        expected, _ = scale_into_wall(expected, 2.0)
    elif correction == "project":
        expected = project_into_wall(expected, 2.0, np.full(7, 5.0))
    commands: tuple[dict[int, float], ...] = (
        dict.fromkeys(NODES, 1.0),
        dict.fromkeys(range(7), 1.0),
        {},
    )
    for command in commands:
        twin.apply(command)
        np.testing.assert_allclose(twin._targets, expected)
    if correction is None:
        twin.apply({101: 0.0}, wait=True)
        expected[0] = 2.0
        np.testing.assert_allclose(twin.get_feedback(), expected)
        twin.stop()
        np.testing.assert_allclose(twin.get_feedback(), 0, atol=1e-10)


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
    make_twin: Callable[..., ActuatorSimKstx06Plus],
    direction: float,
    limits: tuple[float, ...],
    wall_mm: float,
) -> None:
    """Scale the complete pose, including targets not named in the command."""
    actuator = make_twin(max_angle_deg=limits, wall_limit_mm=wall_mm)
    actuator.apply({0: direction})
    actuator.apply({node: direction for node in NODES[1:]})
    expected, factor = scale_into_wall(direction * np.array(limits), wall_mm)
    assert factor < 1.0, "The test pose must need scaling"
    np.testing.assert_allclose(actuator._targets, expected)
    actuator.apply(dict.fromkeys(NODES, 0.0))
    np.testing.assert_array_equal(actuator._targets, np.zeros(len(NODES)))


def _wait_until(
    predicate: Callable[[], bool], what: str, timeout: float = 3.0
) -> None:
    """Poll ``predicate`` until it holds, failing after ``timeout``."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Timed out after {timeout}s waiting for {what}"
            )
        time.sleep(0.002)


@pytest.fixture
def pushes(
    pick_free_port: Callable[[], int], monkeypatch: pytest.MonkeyPatch
) -> Generator[list[dict[str, Any]], None, None]:
    """Every payload the twin pushes, in order, through a real channel.

    The channel runs its law once per push, so each push is recorded
    rather than whatever a physics tick happened to sample.
    """
    seen: list[dict[str, Any]] = []

    def recording_law(
        sim_params: dict[str, Any],
        actuators: dict[str, Any],
        sensors: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Record the twin's payload; publish nothing of interest."""
        seen.append(actuators[_NAME])
        return {"torque": 0.0}, state

    server = ChannelStateServer(
        update_state_fn=recording_law,
        sim_params={},
        sensor_topics=["torque"],
        port=pick_free_port(),
        advance_on_push=True,
    )
    server.start()
    monkeypatch.setattr(settings, "CHANNEL_RPC", f"127.0.0.1:{server.port}")
    yield seen
    server.close()


@pytest.fixture
def make_twin() -> Generator[Callable[..., ActuatorSimKstx06Plus], None, None]:
    """Factory building twins, stopped in teardown so no tick thread leaks.

    Tests that also take ``pushes`` list it first, so the channel outlives
    the twins' final pushes on the way back to neutral.
    """
    created: list[ActuatorSimKstx06Plus] = []

    def _make(**overrides: Any) -> ActuatorSimKstx06Plus:
        twin = ActuatorSimKstx06Plus(_config(**overrides))
        created.append(twin)
        return twin

    yield _make
    for twin in created:
        twin.stop()


# --------------------------------------------------------------------- #
# Motion
# --------------------------------------------------------------------- #
def test_twin_starts_at_rest_on_neutral(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """Before any command every joint reads 0 deg, like an activated foil."""
    feedback = make_twin().get_feedback()

    assert feedback.shape == (
        len(NODES),
    ), f"Feedback must have one angle per joint, got {feedback.shape}"
    assert np.all(feedback == 0.0), "Every joint must start at 0 deg"


@pytest.mark.parametrize(
    ("overrides", "command", "joint", "angle_deg"),
    [
        ({}, {0: 1.0}, 0, 5.0),
        ({}, {1: -0.5}, 1, -2.5),
        (
            {"max_angle_deg": (5.0, 5.0, 4.0, 3.0, 3.0, 2.0, 2.0)},
            {6: -1.0},
            6,
            -2.0,
        ),
        ({}, {103: 0.4}, 2, 2.0),
    ],
    ids=["full-command", "negative-command", "own-angle-limit", "node-keyed"],
)
def test_command_settles_on_the_scaled_target(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
    overrides: dict[str, Any],
    command: dict[int, float],
    joint: int,
    angle_deg: float,
) -> None:
    """U settles at u * max_angle_deg[i] geometric degrees; others hold.

    Geometric, so no direction sign: joint 1 is mounted reversed, yet +1
    still reads +5 deg, as the hardware's feedback would.
    """
    twin = make_twin(**overrides)

    twin.apply(command, wait=True)

    expected = np.zeros(len(NODES))
    expected[joint] = angle_deg
    feedback = twin.get_feedback()
    assert np.array_equal(
        feedback, expected
    ), f"Joint {joint} must settle exactly on {angle_deg} deg, got {feedback}"


def test_each_joint_ramps_within_its_own_limits(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """The pushed angles move within each joint's own dynamic limits.

    One push per tick while moving, so consecutive pushes are consecutive
    generator steps. Joint 1 gets tighter limits than joint 2, and joint 2
    twice the move. Moving together, joint 1 still has the most to do and
    sets the pace at its own velocity limit; joint 2 goes twice as fast,
    faster than joint 1 may, within its own limits.
    """
    tight_velocity, tight_acceleration = 5.0, 20.0
    twin = make_twin(
        max_velocity_deg_s=(tight_velocity,)
        + (JOINT_VELOCITY_LIMIT_DEG_S,) * 6,
        max_acceleration_deg_s2=(tight_acceleration,)
        + (JOINT_ACCELERATION_LIMIT_DEG_S2,) * 6,
    )

    twin.apply({0: 0.5, 1: 1.0}, wait=True)

    # From rest at neutral, then one row per tick while moving.
    rest = [0.0] * len(NODES)
    angles = np.array([rest] + [push["joint_angles_deg"] for push in pushes])
    peaks = {}
    for joint, v_max, a_max in (
        (0, tight_velocity, tight_acceleration),
        (1, JOINT_VELOCITY_LIMIT_DEG_S, JOINT_ACCELERATION_LIMIT_DEG_S2),
    ):
        velocities = np.diff(angles[:, joint]) / SETPOINT_PERIOD_S
        accelerations = np.diff(velocities, prepend=0.0) / SETPOINT_PERIOD_S
        assert (
            np.max(np.abs(velocities)) <= v_max + 1e-6
        ), f"Joint {joint} moved faster than its velocity limit"
        assert (
            np.max(np.abs(accelerations)) <= a_max + 1e-6
        ), f"Joint {joint} changed speed faster than its acceleration limit"
        peaks[joint] = np.max(np.abs(velocities))
    assert peaks[0] == pytest.approx(
        tight_velocity, abs=0.05
    ), "Joint 1 must move at its own velocity limit, not another's"
    assert (
        peaks[1] > tight_velocity + 1.0
    ), "Joint 2 must not be held to joint 1's tighter limits"


@pytest.mark.parametrize(
    "command",
    [{7: 0.5}, {-1: 0.5}, {108: 0.5}, {0: 0.1, 101: 0.2}],
    ids=["eighth-position", "negative-position", "load-cell-node", "mixed"],
)
def test_command_for_a_missing_joint_raises(
    make_twin: Callable[..., ActuatorSimKstx06Plus], command: dict[int, float]
) -> None:
    """A key naming no joint raises, as on the hardware, and nothing moves."""
    twin = make_twin()

    with pytest.raises(ValueError, match="names no joint"):
        twin.apply(command)

    time.sleep(_QUIET_WINDOW_S)
    assert np.all(
        twin.get_feedback() == 0.0
    ), "A rejected command must not move any joint"


def test_wait_is_bounded_by_wait_timeout(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """``wait=True`` returns after wait_timeout_s even mid-move, no raise.

    A full 5 deg move takes about 0.66 s; the wait gives up at 0.05 s.
    """
    twin = make_twin(wait_timeout_s=0.05)

    start = time.monotonic()
    twin.apply({0: 1.0}, wait=True)
    elapsed = time.monotonic() - start

    assert (
        elapsed < 0.4
    ), f"wait=True must give up after wait_timeout_s, took {elapsed:.2f}s"
    assert (
        twin.get_feedback()[0] < 5.0
    ), "The joint must still be on its way when the bounded wait returns"


@pytest.mark.parametrize(
    ("signs", "node"),
    [
        ((1, -1, 1, 1, 1, -1, 1), 104),
        ((1,) * 7, 102),
        ((-1, 1, -1, 1, -1, 1, -1), 101),
    ],
    ids=["one-joint-flipped", "all-positive", "odd-joints-inverted"],
)
def test_a_flip_mask_unlike_the_foils_mounting_is_refused(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
    signs: tuple[int, ...],
    node: int,
) -> None:
    """joint_signs must match how the foil's joints are mounted.

    A wrong sign never shows in the joint feedback, on the real foil as
    here, since the driver applies it both ways; it only mirrors that
    joint's motion. Refusing it when the twin is built makes the mistake
    fail loudly in simulation, before any run.
    """
    with pytest.raises(ValueError, match=rf"joint node {node}"):
        make_twin(joint_signs=signs)


def test_a_joint_count_other_than_the_foils_is_refused(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """The foil has seven joints; its geometry needs all seven angles."""
    with pytest.raises(ValueError, match="7 joints"):
        make_twin(joint_nodes=(101, 102, 103), joint_signs=None)


def test_set_mode_accepts_only_position(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """Position is the KSTX06plus's only mode; the twin refuses the others."""
    twin = make_twin()
    twin.set_mode("position")

    with pytest.raises(ValueError, match="only supports 'position'"):
        twin.set_mode("speed")


# --------------------------------------------------------------------- #
# What the twin pushes
# --------------------------------------------------------------------- #
def test_first_push_is_the_neutral_foil(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """Building the twin tells the channel the foil is at neutral.

    The push happens before construction returns, so a command sent at
    once cannot overtake it.
    """
    twin = make_twin()
    twin.apply({0: 1.0})

    first = pushes[0]
    assert (
        set(first) == _PAYLOAD_KEYS
    ), f"The payload must carry exactly {_PAYLOAD_KEYS}, got {set(first)}"
    assert first["joint_angles_deg"] == [0.0] * len(
        NODES
    ), "The first push must be every joint at 0 deg"
    assert first["chord_m"] == pytest.approx(
        0.125, abs=1e-12
    ), "The neutral foil's chord is the setup's 125 mm"


def test_each_push_is_the_foil_at_its_joint_angles(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """The pushed shape is exactly the foil geometry at the joint angles."""
    twin = make_twin()

    twin.apply({0: 0.3, 3: -0.6, 6: 0.2}, wait=True)

    last = pushes[-1]
    assert (
        last["joint_angles_deg"] == twin.get_feedback().tolist()
    ), "The last push must carry the angles the joints settled on"
    for push in (pushes[len(pushes) // 2], last):
        shape = foil_shape(push["joint_angles_deg"])
        assert (
            push["chord_m"] == shape.chord_m
        ), "A pushed chord must be the foil's chord at the joint angles"
        assert (
            push["span_m"] == shape.span_m
        ), "A pushed span must be the foil's span"
        assert np.array_equal(
            np.array(push["coordinates"]), shape.coordinates
        ), "A pushed profile must be the foil's at the joint angles"


def test_the_shape_payload_is_the_foil_at_the_joint_angles() -> None:
    """What the twin pushes for a pose, without a twin or a channel.

    The shape is the geometry's at those angles, in plain lists the
    channel's RPC can carry.
    """
    angles = [1.0, 2.0, 0.0, -1.0, 0.0, 1.0, 0.0]

    payload = shape_payload(angles)

    shape = foil_shape(angles)
    assert (
        set(payload) == _PAYLOAD_KEYS
    ), f"The payload must carry exactly {_PAYLOAD_KEYS}, got {set(payload)}"
    assert (
        payload["joint_angles_deg"] == angles
    ), "The payload carries the angles as given"
    assert (
        payload["chord_m"] == shape.chord_m
    ), "The chord must be the foil's at the joint angles"
    assert payload["span_m"] == shape.span_m, "The span must be the foil's"
    assert (
        payload["coordinates"] == shape.coordinates.tolist()
    ), "The profile must be the foil's at the joint angles, as a list"


def test_each_push_is_the_shape_payload_at_its_joint_angles(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """The twin pushes exactly what ``shape_payload`` gives for its angles."""
    twin = make_twin()

    twin.apply({0: 0.3, 3: -0.6, 6: 0.2}, wait=True)

    for push in (pushes[0], pushes[len(pushes) // 2], pushes[-1]):
        assert push == shape_payload(
            push["joint_angles_deg"]
        ), "A push must be shape_payload at the angles it carries"


def test_nothing_is_pushed_while_the_joints_are_still(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """Once the joints settle the pushes stop: a still foil costs nothing."""
    twin = make_twin()
    twin.apply({2: 0.2}, wait=True)
    settled = len(pushes)

    time.sleep(_QUIET_WINDOW_S)

    assert (
        len(pushes) == settled
    ), "No push may follow once every joint has stopped moving"


def test_stop_returns_to_neutral_and_ends_the_pushes(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """stop() ramps every joint back to 0 deg, pushes that, then goes quiet."""
    twin = make_twin()
    twin.apply({0: 0.4, 4: -0.4}, wait=True)

    twin.stop()
    stopped = len(pushes)
    time.sleep(_QUIET_WINDOW_S)

    assert np.all(
        twin.get_feedback() == 0.0
    ), "stop() must bring every joint back to 0 deg"
    assert pushes[-1]["joint_angles_deg"] == [0.0] * len(
        NODES
    ), "The last push must be the neutral foil"
    assert len(pushes) == stopped, "Nothing may be pushed after stop() returns"


def test_uncoupled_twin_still_moves(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no channel configured the twin moves and pushes nothing."""
    monkeypatch.setattr(settings, "CHANNEL_RPC", None)
    twin = make_twin()

    twin.apply({0: 0.2}, wait=True)

    assert twin.get_feedback()[0] == 1.0, "The joint must still move"
    assert (
        twin._channel_client is None
    ), "No channel client may be created when no channel is configured"


# --------------------------------------------------------------------- #
# The soft wall
# --------------------------------------------------------------------- #
# Every joint bent the same way: link 7's tip at -47.65 mm.
_PAST_WALL = (9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0)


def test_the_twin_scales_a_pose_past_the_wall(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """The simulation settles on the scaled target pose."""
    twin = make_twin(max_angle_deg=10.0, wall_limit_mm=25.0)

    twin.apply(
        {i: angle / 10.0 for i, angle in enumerate(_PAST_WALL)}, wait=True
    )

    expected, _ = scale_into_wall(_PAST_WALL, 25.0)
    np.testing.assert_allclose(
        twin.get_feedback()[: len(NODES)],
        expected,
        atol=1e-9,
        err_msg="The twin must settle on the pose scaled into the wall",
    )


def test_disabled_tip_limit_leaves_targets_unchanged(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """Disabling the tip limit leaves the requested pose unchanged."""
    twin = make_twin(wall_limit_mm=None)

    twin.apply({i: 1.0 for i in range(len(NODES))}, wait=True)

    feedback = twin.get_feedback()[: len(NODES)]
    assert np.array_equal(
        feedback, np.full(len(NODES), 5.0)
    ), f"At 5 deg every joint must settle on +5 deg, got {feedback}"


# Joints past 5 deg bending opposite ways: link 7's tip at -7.9 mm.
_INSIDE_WALL = (8.0, -9.0, 9.0, -8.0, 7.0, -6.0, 5.0)
# An agent's step at 30 Hz.
_AGENT_PERIOD_S = 1 / 30
# Where Dreamer pushed on the setup at a 10 deg box, as a command: a pose
# past the wall, which every command, with its noise, is scaled into.
_PUSHING = np.array([0.8, 0.7, 0.5, -0.3, 0.5, 0.1, 0.6])


def _tips_mm(poses: list[dict[str, Any]]) -> np.ndarray:
    """How far link 7's tip is from the centreline in each pushed pose, mm."""
    angles = np.array([pose["joint_angles_deg"] for pose in poses])
    return np.abs(link_tip_mm(angles)[:, 1])


def test_the_twin_moves_its_joints_together(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """From neutral, every pose pushed is on the straight line to the target.

    Every joint has done the same share of its move at each tick, rather
    than the joints with less to do arriving first.
    """
    twin = make_twin(max_angle_deg=10.0, wall_limit_mm=25.0)

    twin.apply({i: a / 10.0 for i, a in enumerate(_INSIDE_WALL)}, wait=True)

    moving = [pose["joint_angles_deg"] for pose in pushes[1:]]
    assert moving, "The twin must have pushed the move"
    shares = np.array(moving) / np.array(_INSIDE_WALL)
    spread = float(np.max(np.ptp(shares, axis=1)))
    assert (
        spread <= 1e-9
    ), f"The joints have done different shares of their moves, by {spread}"


@pytest.mark.parametrize("wall_violation", ["scale", "project"])
def test_poses_changing_every_step_never_take_the_tip_past_the_wall(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
    wall_violation: str,
) -> None:
    """An agent pushing past the wall at 30 Hz, in a 10 deg box: never past.

    Noisy poses round one past the wall, as Dreamer sent on the setup: the
    joints chase targets they never reach. Every target is scaled into the
    wall, and so must every pose the joints pass through be.
    """
    twin = make_twin(
        max_angle_deg=10.0, wall_limit_mm=25.0, wall_violation=wall_violation
    )
    rng = np.random.default_rng(0)

    for _ in range(60):
        command = np.clip(_PUSHING + rng.normal(0.0, 0.4, len(NODES)), -1, 1)
        twin.apply({i: float(u) for i, u in enumerate(command)})
        time.sleep(_AGENT_PERIOD_S)

    tips = _tips_mm(list(pushes))
    assert len(tips) > 100, f"Expected a push per tick, got {len(tips)}"
    assert tips.max() <= 25.0 + 1e-6, (
        f"Link 7's tip reached {tips.max():.2f} mm, past the 25 mm wall, on "
        f"{np.mean(tips > 25.0):.0%} of the poses pushed"
    )


def test_a_pose_past_the_wall_in_the_joints_motion_is_never_pushed(
    pushes: list[dict[str, Any]],
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """Each tick's pose is guarded too, not only each command's target.

    Here the targets are set past the wall directly, as the joints' own
    motion between targets can carry a pose: the twin pushes the pose
    scaled into the wall instead, every tick, and settles there.
    """
    twin = make_twin(max_angle_deg=10.0, wall_limit_mm=25.0)
    expected, _ = scale_into_wall(_PAST_WALL, 25.0)

    with twin._state:
        twin._targets = list(_PAST_WALL)
    _wait_until(
        lambda: np.allclose(twin.get_feedback()[: len(NODES)], expected),
        "the twin to settle on the pose scaled into the wall",
    )

    tips = _tips_mm(list(pushes))
    assert (
        tips.max() <= 25.0 + 1e-6
    ), f"Link 7's tip was pushed to {tips.max():.2f} mm, past the wall"


@pytest.mark.parametrize("node_keys", [False, True])
def test_sequential_controls_use_geometric_order_and_preserve_targets(
    make_twin: Callable[..., ActuatorSimKstx06Plus], node_keys: bool
) -> None:
    """Node keys and positional keys select the same physical pose."""
    nodes = NODES
    limits = (6.0, 10.0, 5.0, 8.0, 7.0, 4.0, 9.0)
    actuator = make_twin(
        joint_nodes=nodes,
        joint_signs=None,
        max_angle_deg=limits,
        wall_limit_mm=12.0,
        action_mapping="sequential",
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
        action_mapping="sequential",
        wall_limit_mm=12.0,
    )
    expected = mapper.decode([by_node[node] for node in NODES])
    actuator.apply(command)
    np.testing.assert_allclose(
        [actuator._targets[actuator.joint_nodes.index(node)] for node in NODES],
        expected,
        atol=1e-10,
    )
    before = np.array(
        [actuator._targets[actuator.joint_nodes.index(node)] for node in NODES]
    )
    with pytest.raises(ValueError, match="every foil joint"):
        actuator.apply({nodes[0]: 0.2})
    np.testing.assert_array_equal(
        [actuator._targets[actuator.joint_nodes.index(node)] for node in NODES],
        before,
    )
    actuator.apply(dict.fromkeys(nodes, 0.0))
    np.testing.assert_allclose(
        [actuator._targets[actuator.joint_nodes.index(node)] for node in NODES],
        0,
        atol=1e-12,
    )


# The 10 deg range's grid in normalized steps, as BEACON samples it.
_GRID = np.round(np.arange(-1.0, 1.01, 0.2), 1)


@pytest.mark.parametrize("wall_violation", ["scale", "project"])
@pytest.mark.parametrize("action_mapping", ["independent", "sequential"])
def test_the_twin_holds_exactly_the_commands_predicted_unchanged(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
    wall_violation: str,
    action_mapping: str,
) -> None:
    """held_unchanged names the commands whose target the wall leaves alone.

    A search that measures only those records the pose the foil held. Grid
    commands at a 10 deg range reach both sides of a 35 mm wall.
    """
    twin = make_twin(
        max_angle_deg=10.0,
        wall_limit_mm=35.0,
        wall_violation=wall_violation,
        action_mapping=action_mapping,
    )
    actions = np.random.default_rng(0).choice(_GRID, size=(300, 7))

    held = held_unchanged(twin.config, actions)
    poses = target_poses_deg(twin.config, actions)

    for action, pose, kept in zip(actions, poses, held, strict=True):
        twin.apply(dict(enumerate(action)))
        assert np.allclose(twin._targets, pose, atol=1e-9) == kept, (
            f"The twin must hold {action} as commanded if and only if it is "
            f"predicted unchanged ({kept}); it targets {twin._targets}"
        )
    if action_mapping == "independent":
        assert (
            0 < held.sum() < len(held)
        ), "The grid must reach both inside and past the wall"


def test_projection_at_default_range_matches_hardware_geometry(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """Projection remains active at narrow ranges and wait uses its result."""
    twin = make_twin(wall_violation="project", wall_limit_mm=25.0)
    twin.apply(dict.fromkeys(NODES, 1.0), wait=True)
    expected = project_into_wall(np.full(7, 5.0), 25.0, np.full(7, 5.0))
    np.testing.assert_allclose(twin.get_feedback(), expected, atol=1e-9)


@pytest.mark.parametrize("fails", [False, True], ids=["projection", "fallback"])
def test_partial_projection_and_fallback_in_simulation(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    """Complete partial poses, falling back to scaling when projection fails."""
    twin = make_twin(
        max_angle_deg=10.0, wall_violation="project", wall_limit_mm=25.0
    )
    first = np.array([0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0])
    twin.apply(dict(enumerate(first / 10.0)))
    if fails:
        monkeypatch.setattr(
            wall_module,
            "minimize",
            lambda *args, **kwargs: SimpleNamespace(
                success=False, x=np.zeros(7), message="iteration limit"
            ),
        )
        expected, factor = scale_into_wall((10.0, *first[1:]), 25.0)
        assert factor < 1.0, "The complete pose must need scaling"
    else:
        expected = project_into_wall((10.0, *first[1:]), 25.0, np.full(7, 10.0))

    twin.apply({0: 1.0}, wait=True)

    np.testing.assert_allclose(twin._targets, expected, atol=1e-6)
    np.testing.assert_allclose(twin.get_feedback(), expected, atol=1e-6)

    twin.apply(dict.fromkeys(NODES, 0.0), wait=True)
    np.testing.assert_allclose(twin.get_feedback(), np.zeros(7), atol=1e-9)

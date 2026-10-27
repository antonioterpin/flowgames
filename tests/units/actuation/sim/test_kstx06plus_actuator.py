"""Tests for the simulated KSTX06plus: the joints' twin and the foil it pushes.

In simulation the KSTX06plus is a twin that moves like the real joints and
tells the water channel what shape the foil is. These tests pin both
halves. The motion: a command settles on the same target the hardware
would aim for, in geometric degrees; each joint ramps there within its own
velocity and acceleration limits, through the same online trajectory
generator; ``wait=True`` and ``stop()`` behave as on the hardware; a
pose past the soft wall settles scaled into it on a box wider than 5 deg,
as on the hardware, and is sent as asked at 5 deg; and a flip mask unlike
the foil's mounting is refused, since a wrong sign would otherwise go
unseen. The push: once per 10 ms tick while the joints move,
and only then, the twin pushes the joint angles and the foil's shape at
those angles to a real in-process channel server, starting with the
neutral foil. ``shape_payload`` gives that push
for any pose without a twin or a channel, and every push is exactly it,
so a pose scored offline is scored as in a run.
"""

import time
from collections.abc import Callable, Generator
from typing import Any

import numpy as np
import pytest

from flowgames import settings
from flowgames.actuation.hw.kstx06plus.actuator import SETPOINT_PERIOD_S
from flowgames.actuation.hw.kstx06plus.config import (
    JOINT_ACCELERATION_LIMIT_DEG_S2,
    JOINT_VELOCITY_LIMIT_DEG_S,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.hw.kstx06plus.wall import scale_into_wall
from flowgames.actuation.sim.kstx06plus.actuator import (
    ActuatorSimKstx06Plus,
    shape_payload,
)
from flowgames.actuation.sim.kstx06plus.foil import foil_shape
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


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_tip_limit_rejects_partial_command_without_changing_targets(
    direction: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The simulated node applies the same full-pose constraint as hardware."""
    monkeypatch.setattr(settings, "CHANNEL_RPC", None)
    actuator = ActuatorSimKstx06Plus(_config(wall_limit_mm=25.0))
    try:
        actuator.apply({0: direction})
        before = list(actuator._targets)
        with pytest.raises(ValueError, match="wall_limit_mm"):
            actuator.apply({node: direction for node in NODES[1:]})
        assert actuator._targets == before, "Rejected commands must be atomic"
        actuator.apply(dict.fromkeys(NODES, 0.0))
        assert all(t == 0.0 for t in actuator._targets), "Neutral is valid"
    finally:
        actuator.stop()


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
    generator steps. Joint 1 gets tighter limits than joint 2 and the same
    move, so each must keep to its own, and only joint 1 is held back.
    """
    tight_velocity, tight_acceleration = 5.0, 20.0
    twin = make_twin(
        max_velocity_deg_s=(tight_velocity,)
        + (JOINT_VELOCITY_LIMIT_DEG_S,) * 6,
        max_acceleration_deg_s2=(tight_acceleration,)
        + (JOINT_ACCELERATION_LIMIT_DEG_S2,) * 6,
    )

    twin.apply({0: 0.5, 1: 0.5}, wait=True)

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
    """At a 10 deg box the twin settles on the pose scaled into 25 mm."""
    twin = make_twin(max_angle_deg=10.0)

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


def test_the_twin_sends_every_pose_as_asked_at_5_deg(
    make_twin: Callable[..., ActuatorSimKstx06Plus],
) -> None:
    """The bypass, as on the hardware: every joint at +5 deg, unscaled."""
    twin = make_twin()

    twin.apply({i: 1.0 for i in range(len(NODES))}, wait=True)

    feedback = twin.get_feedback()[: len(NODES)]
    assert np.array_equal(
        feedback, np.full(len(NODES), 5.0)
    ), f"At 5 deg every joint must settle on +5 deg, got {feedback}"

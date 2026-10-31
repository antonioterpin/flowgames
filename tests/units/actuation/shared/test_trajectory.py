"""Tests for the online trajectory generator, one tick at a time.

The generator turns a stream of targets into setpoints that never break the
velocity and acceleration limits, however the targets jump. These tests pin
that contract on random target streams, then what makes it safe and smooth:
the setpoint never leaves the range of the targets it was given, lands
exactly on a fixed target and stays there, bends smoothly when the target
changes mid-move, and draws the textbook LSPB profile when the target never
changes. Limits that no motion could honour are refused.

Joints that shape one foil move together (``step_together``): one joint
alone moves as ``step`` moves it; every joint keeps its own limits and
stays within the range of its own targets, however the poses jump; from
rest, every joint moves on the straight line to its target and all land on
the same tick, when the joint with the most to do would land alone; a joint
already on its target stays still; and states, targets and limits must
come one per joint.
"""

import itertools
import math
import random

import pytest

from flowgames.actuation.shared.trajectory import (
    MotionLimits,
    MotionState,
    step,
    step_together,
)

# The joints' limits, 0.6 rad/s and 0.8 rad/s^2, in degrees.
LIMITS = MotionLimits(
    max_velocity=math.degrees(0.6), max_acceleration=math.degrees(0.8)
)
DT = 0.01  # the KSTX06plus setpoint period, in seconds
AT_REST = MotionState(position=0.0, velocity=0.0)

# Relative slack for float rounding when a value is compared to a limit.
_SLACK = 1e-9
# Absolute slack, in degrees, for positions compared to a target.
_POSITION_SLACK = 1e-9


def _run(
    targets: list[float], start: MotionState = AT_REST, dt: float = DT
) -> list[MotionState]:
    """Steps the generator once per target and returns each new state."""
    states: list[MotionState] = []
    state = start
    for target in targets:
        state = step(state, target, LIMITS, dt)
        states.append(state)
    return states


def _random_streams(
    rate: int, amplitude: float, n_streams: int = 30, n_ticks: int = 400
) -> list[list[float]]:
    """Seeded random targets, as an agent acting every ``rate`` ticks sends.

    Each target is drawn from [-amplitude, amplitude] and held ``rate``
    ticks.
    """
    rng = random.Random(rate)
    streams = []
    for _ in range(n_streams):
        stream: list[float] = []
        while len(stream) < n_ticks:
            stream += [rng.uniform(-amplitude, amplitude)] * rate
        streams.append(stream[:n_ticks])
    return streams


def _arrival_tick(states: list[MotionState], target: float) -> int | None:
    """The first tick at which the state is exactly at rest on ``target``."""
    landed = MotionState(position=target, velocity=0.0)
    return next((i for i, s in enumerate(states) if s == landed), None)


# --- The limits ------------------------------------------------------------


@pytest.mark.parametrize("dt", [0.002, DT])
@pytest.mark.parametrize("rate", [1, 3, 10, 100])
def test_random_targets_never_break_the_limits(rate: int, dt: float) -> None:
    """Whatever the targets do, speed and acceleration stay within limits.

    The targets span +/-50, so moves are long enough to reach the velocity
    limit as well as the acceleration limit.
    """
    max_dv = LIMITS.max_acceleration * dt * (1 + _SLACK)
    max_v = LIMITS.max_velocity * (1 + _SLACK)
    for targets in _random_streams(rate, amplitude=50.0):
        previous = AT_REST
        for state in _run(targets, dt=dt):
            assert (
                abs(state.velocity) <= max_v
            ), "The setpoint moved faster than the velocity limit"
            assert (
                abs(state.velocity - previous.velocity) <= max_dv
            ), "The setpoint's velocity changed faster than a_max allows"
            previous = state


@pytest.mark.parametrize("rate", [1, 3, 10, 25])
def test_the_setpoint_never_leaves_the_range_of_its_targets(rate: int) -> None:
    """The setpoint stays between the lowest and highest target so far.

    This is what keeps it inside +/-max_angle_deg, since every target is.
    """
    for targets in _random_streams(rate, amplitude=5.0):
        low = high = AT_REST.position
        for target, state in zip(targets, _run(targets)):
            low, high = min(low, target), max(high, target)
            assert (
                low - _POSITION_SLACK
                <= state.position
                <= high + _POSITION_SLACK
            ), "The setpoint left the range of the targets it was given"


# --- Arriving ---------------------------------------------------------------


@pytest.mark.parametrize("target", [0.0, 0.001, 1.0, -7.5, 10.0])
def test_a_fixed_target_is_reached_exactly_and_held(target: float) -> None:
    """The setpoint lands exactly on a fixed target, never past it, and stays.

    Includes a target closer than one tick of braking (0.001), where the
    textbook braking rule would hop across it forever.
    """
    states = _run([target] * 300)
    arrival = _arrival_tick(states, target)
    assert arrival is not None, "The setpoint never came to rest on the target"
    assert all(
        s == MotionState(position=target, velocity=0.0)
        for s in states[arrival:]
    ), "The setpoint left the target after landing on it"
    assert all(
        (target - s.position) * (target - AT_REST.position) >= 0 for s in states
    ), "The setpoint went past the target before settling"


@pytest.mark.parametrize(
    "new_target",
    [-3.0, 2.5],
    ids=["new-target-behind", "new-target-ahead-but-too-close-to-stop-for"],
)
def test_a_new_target_mid_move_keeps_velocity_continuous(
    new_target: float,
) -> None:
    """A target change mid-move bends the motion without a velocity jump.

    Heading for +5 deg, the joint is at about +2.1 deg and 14 deg/s at
    0.3 s, too fast to stop on +2.5 deg. Either way it must not pass +5,
    and must end exactly on the new target.
    """
    states = _run([5.0] * 30 + [new_target] * 200)
    velocities = [AT_REST.velocity] + [s.velocity for s in states]
    max_dv = LIMITS.max_acceleration * DT * (1 + _SLACK)
    assert all(
        abs(after - before) <= max_dv
        for before, after in itertools.pairwise(velocities)
    ), "Velocity jumped when the target changed"
    assert (
        max(s.position for s in states) < 5.0
    ), "The setpoint passed the target it was heading for before the change"
    assert states[-1] == MotionState(
        position=new_target, velocity=0.0
    ), "The setpoint did not come to rest exactly on the new target"


@pytest.mark.parametrize("distance", [5.0, 40.0], ids=["triangle", "trapezoid"])
def test_a_fixed_target_from_rest_follows_the_lspb_profile(
    distance: float,
) -> None:
    """From rest, a fixed target takes the LSPB time and reaches its speed.

    5 deg is too short to reach the velocity limit (a triangle); 40 deg
    reaches it and cruises (a trapezoid).
    """
    v_max, a_max = LIMITS.max_velocity, LIMITS.max_acceleration
    if distance >= v_max**2 / a_max:
        peak, duration = v_max, distance / v_max + v_max / a_max
    else:
        peak, duration = math.sqrt(a_max * distance), 2 * math.sqrt(
            distance / a_max
        )
    states = _run([distance] * 300)
    arrival = _arrival_tick(states, distance)
    assert arrival is not None, "The setpoint never came to rest on the target"
    assert (
        abs((arrival + 1) * DT - duration) <= 2 * DT
    ), "The move took longer or shorter than the LSPB profile"
    assert (
        abs(max(s.velocity for s in states) - peak) <= a_max * DT
    ), "The move's top speed differs from the LSPB profile's"


# --- Moving together --------------------------------------------------------

N_JOINTS = 7
# Joint 2 at half the others' limits, the rest as the KSTX06plus joints'.
MIXED_LIMITS = tuple(
    (
        MotionLimits(
            max_velocity=LIMITS.max_velocity / 2,
            max_acceleration=LIMITS.max_acceleration / 2,
        )
        if joint == 1
        else LIMITS
    )
    for joint in range(N_JOINTS)
)
POSE_AT_REST = (AT_REST,) * N_JOINTS


def _run_together(
    poses: list[tuple[float, ...]],
    start: tuple[MotionState, ...] = POSE_AT_REST,
    limits: tuple[MotionLimits, ...] = (LIMITS,) * N_JOINTS,
    dt: float = DT,
) -> list[tuple[MotionState, ...]]:
    """Steps the joints together once per target pose; returns each tick's."""
    ticks: list[tuple[MotionState, ...]] = []
    states = start
    for pose in poses:
        states = step_together(states, pose, limits, dt)
        ticks.append(states)
    return ticks


def _random_pose_streams(
    rate: int, amplitude: float, n_streams: int = 10, n_ticks: int = 400
) -> list[list[tuple[float, ...]]]:
    """Seeded random poses, as an agent acting every ``rate`` ticks sends.

    Each joint's target is drawn from [-amplitude, amplitude], and each pose
    held ``rate`` ticks.
    """
    rng = random.Random(rate)
    streams = []
    for _ in range(n_streams):
        stream: list[tuple[float, ...]] = []
        while len(stream) < n_ticks:
            pose = tuple(
                rng.uniform(-amplitude, amplitude) for _ in range(N_JOINTS)
            )
            stream += [pose] * rate
        streams.append(stream[:n_ticks])
    return streams


def _landing_tick(
    ticks: list[tuple[MotionState, ...]], joint: int, target: float
) -> int | None:
    """The first tick from which ``joint`` rests on ``target`` for good."""
    landed = MotionState(position=target, velocity=0.0)
    if not ticks or ticks[-1][joint] != landed:
        return None
    tick = len(ticks) - 1
    while tick > 0 and ticks[tick - 1][joint] == landed:
        tick -= 1
    return tick


@pytest.mark.parametrize("rate", [1, 3, 10, 100])
def test_one_joint_together_moves_as_step_moves_it(rate: int) -> None:
    """With a single joint, moving together is the one-joint generator."""
    for targets in _random_streams(rate, amplitude=50.0):
        alone = _run(targets)
        together = [
            states[0]
            for states in _run_together(
                [(t,) for t in targets], start=(AT_REST,), limits=(LIMITS,)
            )
        ]
        for one, other in zip(alone, together):
            assert one.position == pytest.approx(
                other.position, abs=1e-9
            ), "One joint moving together left the one-joint path"
            assert one.velocity == pytest.approx(
                other.velocity, abs=1e-9
            ), "One joint moving together left the one-joint velocity"


@pytest.mark.parametrize(
    "limits", [(LIMITS,) * N_JOINTS, MIXED_LIMITS], ids=["same", "mixed"]
)
@pytest.mark.parametrize("dt", [0.002, DT])
@pytest.mark.parametrize("rate", [1, 3, 10, 100])
def test_random_poses_never_break_any_joints_limits(
    rate: int, dt: float, limits: tuple[MotionLimits, ...]
) -> None:
    """Whatever the poses do, every joint keeps its own speed and acceleration.

    The targets span +/-50, so moves are long enough to reach the velocity
    limit as well as the acceleration limit.
    """
    for poses in _random_pose_streams(rate, amplitude=50.0):
        previous = POSE_AT_REST
        for states in _run_together(poses, limits=limits, dt=dt):
            for joint, (before, after) in enumerate(zip(previous, states)):
                own = limits[joint]
                assert abs(after.velocity) <= own.max_velocity * (
                    1 + _SLACK
                ), f"Joint {joint} moved faster than its velocity limit"
                assert abs(
                    after.velocity - before.velocity
                ) <= own.max_acceleration * dt * (
                    1 + _SLACK
                ), f"Joint {joint}'s velocity changed faster than a_max allows"
            previous = states


@pytest.mark.parametrize(
    "limits", [(LIMITS,) * N_JOINTS, MIXED_LIMITS], ids=["same", "mixed"]
)
@pytest.mark.parametrize("rate", [1, 3, 10, 25])
def test_no_joint_ever_leaves_the_range_of_its_targets(
    rate: int, limits: tuple[MotionLimits, ...]
) -> None:
    """Each joint stays between its own lowest and highest target so far.

    This is what keeps every joint inside its box, since every target is,
    however the joints are made to move together.
    """
    for poses in _random_pose_streams(rate, amplitude=5.0):
        low = [AT_REST.position] * N_JOINTS
        high = [AT_REST.position] * N_JOINTS
        for pose, states in zip(poses, _run_together(poses, limits=limits)):
            for joint, (target, state) in enumerate(zip(pose, states)):
                low[joint] = min(low[joint], target)
                high[joint] = max(high[joint], target)
                assert (
                    low[joint] - _POSITION_SLACK
                    <= state.position
                    <= high[joint] + _POSITION_SLACK
                ), f"Joint {joint} left the range of the targets it was given"


# Start and target poses, deg; joints 4 and 7 are already on their targets.
# From 0, joint 5 has the farthest to go, but joint 2, at half the limits
# in MIXED_LIMITS, has the most to do there.
_MOVES = [
    ((0.0,) * N_JOINTS, (5.0, -6.0, 1.0, 0.0, 9.5, -0.2, 0.0)),
    (
        (2.0, 2.0, -1.0, 4.0, 0.0, -6.0, 3.0),
        (-8.0, 2.5, 6.0, 4.0, 1.0, 10.0, 3.0),
    ),
]


@pytest.mark.parametrize(
    "limits", [(LIMITS,) * N_JOINTS, MIXED_LIMITS], ids=["same", "mixed"]
)
@pytest.mark.parametrize(("start", "target"), _MOVES, ids=["from-0", "between"])
def test_from_rest_every_joint_moves_on_the_line_to_its_target(
    start: tuple[float, ...],
    target: tuple[float, ...],
    limits: tuple[MotionLimits, ...],
) -> None:
    """From rest, every joint has done the same share of its move each tick.

    So the pose moves on the straight line from the start to the target,
    and keeps the shapes in between, rather than some joints arriving
    while others have barely set off. Joints already on their targets do
    not move at all.
    """
    rest = tuple(MotionState(position=p, velocity=0.0) for p in start)
    for states in _run_together([target] * 600, start=rest, limits=limits):
        shares = [
            (state.position - s) / (t - s)
            for state, s, t in zip(states, start, target)
            if t != s
        ]
        assert max(shares) - min(shares) <= 1e-9, (
            "The joints have done different shares of their moves: "
            f"{[round(share, 4) for share in shares]}"
        )
        for state, s, t in zip(states, start, target):
            if t == s:
                assert state == MotionState(
                    position=s, velocity=0.0
                ), "A joint already on its target moved"


@pytest.mark.parametrize(
    "limits", [(LIMITS,) * N_JOINTS, MIXED_LIMITS], ids=["same", "mixed"]
)
@pytest.mark.parametrize(("start", "target"), _MOVES, ids=["from-0", "between"])
def test_every_joint_lands_when_the_one_with_most_to_do_would_alone(
    start: tuple[float, ...],
    target: tuple[float, ...],
    limits: tuple[MotionLimits, ...],
) -> None:
    """All joints land on the same tick, and stay; no move takes longer.

    That tick is when the slowest joint, moving alone, would land: the
    joint with the farthest to go or, at the mixed limits from 0, joint 2
    at half the others' limits.
    """
    rest = tuple(MotionState(position=p, velocity=0.0) for p in start)
    ticks = _run_together([target] * 600, start=rest, limits=limits)
    landings = {
        joint: _landing_tick(ticks, joint, t)
        for joint, t in enumerate(target)
        if t != start[joint]
    }
    assert None not in landings.values(), "A joint never landed"
    assert (
        len(set(landings.values())) == 1
    ), f"The joints landed on different ticks: {landings}"

    def alone(joint: int) -> int | None:
        states: list[MotionState] = []
        state = rest[joint]
        for _ in range(600):
            state = step(state, target[joint], limits[joint], DT)
            states.append(state)
        return _arrival_tick(states, target[joint])

    slowest = max(alone(joint) or 0 for joint in landings)
    assert next(iter(landings.values())) == slowest, (
        "Moving together must take as long as the slowest joint alone, "
        "no longer"
    )


def test_poses_states_and_limits_come_one_per_joint() -> None:
    """A missing joint in any of the three is refused, not zipped away."""
    with pytest.raises(ValueError, match="one per joint"):
        step_together(
            POSE_AT_REST, (1.0,) * (N_JOINTS - 1), (LIMITS,) * N_JOINTS, DT
        )
    with pytest.raises(ValueError, match="one per joint"):
        step_together(POSE_AT_REST, (1.0,) * N_JOINTS, (LIMITS,) * 2, DT)


# --- The limits themselves --------------------------------------------------


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
@pytest.mark.parametrize("field", ["max_velocity", "max_acceleration"])
def test_limits_must_be_positive_and_finite(field: str, value: float) -> None:
    """A zero, negative, NaN or infinite limit is refused at construction."""
    limits = {"max_velocity": 1.0, "max_acceleration": 1.0, field: value}
    with pytest.raises(ValueError, match=field):
        MotionLimits(**limits)

"""Online trajectory generation, within velocity and acceleration limits.

An agent may send a joint new targets at any rate, and any distance away.
The generator stands between the two: each tick, it takes the setpoint one
step from where it is, at the velocity it already has, toward the latest
target. It plans nothing further ahead, so a new target is never an
interruption, and velocity never jumps.

Joints that shape one thing together, such as a foil's, move together
(:func:`step_together`): they share one pace, so each has done the same
share of its move at every tick and all land at once, rather than each
joint arriving on its own time through shapes no target asked for.

Each step is a pure function of the previous one: there is no clock, no
thread and no unit. The caller keeps one :class:`MotionState` per joint,
passes the tick length, and works in whatever position unit its limits use
(degrees, for the KSTX06plus joints).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

# A step that ends this close to its target ends exactly on it, so float
# rounding never leaves a setpoint resting a hair away from its target.
_LANDING_TOLERANCE = 1e-9


@dataclass(frozen=True)
class MotionLimits:
    """The limits every setpoint step must respect.

    Attributes:
        max_velocity: Highest speed, in position units per second.
        max_acceleration: Highest rate of change of the velocity, in
            position units per second squared.
    """

    max_velocity: float
    max_acceleration: float

    def __post_init__(self) -> None:
        """Refuses limits that no motion could honour.

        Raises:
            ValueError: If a limit is zero, negative, NaN or infinite.
        """
        for name in ("max_velocity", "max_acceleration"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(
                    f"{name} must be a positive finite number, got {value}."
                )


@dataclass(frozen=True)
class MotionState:
    """Where a setpoint is, and how fast it is moving.

    Attributes:
        position: The setpoint, in the limits' position unit.
        velocity: Its velocity over the last tick, in position units per
            second.
    """

    position: float
    velocity: float


def step(
    state: MotionState, target: float, limits: MotionLimits, dt: float
) -> MotionState:
    """Takes a setpoint one tick toward ``target``, within ``limits``.

    The wanted velocity points at the target, as fast as both the velocity
    limit and the braking speed for the distance left allow. The velocity
    then moves toward it by at most ``max_acceleration * dt``. A setpoint
    too fast to stop at a target that has just moved closer brakes at the
    limit, passes it, and comes back.

    Args:
        state: The setpoint and its velocity after the previous tick.
        target: Where the setpoint should go.
        limits: The velocity and acceleration limits.
        dt: The tick length, in seconds; positive.

    Returns:
        The setpoint and its velocity after this tick.
    """
    distance = target - state.position
    speed = min(
        limits.max_velocity,
        _braking_speed(abs(distance), limits.max_acceleration, dt),
    )
    max_change = limits.max_acceleration * dt
    velocity = min(
        max(math.copysign(speed, distance), state.velocity - max_change),
        state.velocity + max_change,
    )
    position = state.position + velocity * dt
    if abs(target - position) < _LANDING_TOLERANCE:
        # Land exactly. The velocity, at most max_change here, reaches 0
        # on the next tick.
        position = target
    return MotionState(position=position, velocity=velocity)


def step_together(
    states: Sequence[MotionState],
    targets: Sequence[float],
    limits: Sequence[MotionLimits],
    dt: float,
) -> tuple[MotionState, ...]:
    """Takes every joint's setpoint one tick toward its target, together.

    The joints share one pace: the speed per unit of distance left at which
    the joint with the most to do can still brake on its target, as
    :func:`step` would move it alone. Each joint's wanted velocity is its
    own distance at that pace, never faster than its own :func:`step`
    speed. A joint speeds up at most at the same share of the pace's
    acceleration, so from rest every joint has done the same share of its
    move at every tick, and all land on the same tick. It slows down at its
    own full acceleration limit, so, as with :func:`step`, no joint ever
    leaves the range of its targets. One joint alone moves as :func:`step`
    moves it.

    Args:
        states: Each joint's setpoint and velocity after the previous tick.
        targets: Where each joint's setpoint should go.
        limits: Each joint's velocity and acceleration limits.
        dt: The tick length, in seconds; positive.

    Returns:
        Each joint's setpoint and velocity after this tick, in order.

    Raises:
        ValueError: If states, targets and limits are not one per joint.
    """
    if not len(states) == len(targets) == len(limits):
        raise ValueError(
            "step_together needs states, targets and limits one per joint, "
            f"got {len(states)}, {len(targets)} and {len(limits)}."
        )
    distances = [
        target - state.position for state, target in zip(states, targets)
    ]
    moving = [
        (abs(distance), own)
        for distance, own in zip(distances, limits)
        if distance != 0.0
    ]
    # Speed, and acceleration, per unit of distance left: the lowest any
    # moving joint allows itself.
    pace = min(
        (
            min(
                own.max_velocity,
                _braking_speed(distance, own.max_acceleration, dt),
            )
            / distance
            for distance, own in moving
        ),
        default=0.0,
    )
    surge = min(
        (own.max_acceleration / distance for distance, own in moving),
        default=0.0,
    )
    return tuple(
        _advance(
            state,
            target,
            wanted=distance * pace,
            max_speed_up=abs(distance) * surge * dt,
            max_slow_down=own.max_acceleration * dt,
            dt=dt,
        )
        for state, target, distance, own in zip(
            states, targets, distances, limits
        )
    )


def _advance(
    state: MotionState,
    target: float,
    *,
    wanted: float,
    max_speed_up: float,
    max_slow_down: float,
    dt: float,
) -> MotionState:
    """Moves one setpoint a tick, its velocity turned toward ``wanted``.

    Args:
        state: The setpoint and its velocity after the previous tick.
        target: Where the setpoint should go, to land on exactly.
        wanted: The velocity it should have.
        max_speed_up: The most its speed may grow this tick.
        max_slow_down: The most its velocity may change otherwise.
        dt: The tick length, in seconds.

    Returns:
        The setpoint and its velocity after this tick.
    """
    change = wanted - state.velocity
    speeding_up = state.velocity == 0.0 or state.velocity * change > 0.0
    limit = max_speed_up if speeding_up else max_slow_down
    velocity = state.velocity + min(max(change, -limit), limit)
    position = state.position + velocity * dt
    if abs(target - position) < _LANDING_TOLERANCE:
        # Land exactly, as step does; the velocity reaches 0 next tick.
        position = target
    return MotionState(position=position, velocity=velocity)


def _braking_speed(
    distance: float, max_acceleration: float, dt: float
) -> float:
    """The highest speed from which braking still stops within ``distance``.

    Braking at the limit lowers the speed by ``max_acceleration * dt`` each
    tick. Starting this tick at ``(m + f) * max_acceleration * dt``, with
    ``m`` a whole number of ticks and ``0 <= f < 1``, it covers
    ``(m + 1) * (m / 2 + f) * max_acceleration * dt**2``, the final partial
    tick included. Solving that for the speed gives the result; in the last
    tick (``m == 0``) it is ``distance / dt``, which lands on the target.
    Counting whole ticks only would let the setpoint pass the target by up
    to an eighth of ``max_acceleration * dt**2``.

    Args:
        distance: Distance still to go, never negative.
        max_acceleration: The acceleration limit.
        dt: The tick length, in seconds.

    Returns:
        The braking speed, in position units per second.
    """
    unit = max_acceleration * dt * dt
    whole = math.floor((math.sqrt(1.0 + 8.0 * distance / unit) - 1.0) / 2.0)
    fraction = (distance / unit - whole * (whole + 1) / 2.0) / (whole + 1)
    return (whole + fraction) * max_acceleration * dt

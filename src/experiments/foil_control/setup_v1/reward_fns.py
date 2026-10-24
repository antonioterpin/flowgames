"""Reward function registry for foil_control (setup_v1).

``lift_to_drag`` scores a step by the load cell's lift over its drag, drag
floored at 1 mN, through ``optimum.lift_to_drag``, the function the
offline search scores poses with, so the two agree on what lift over drag
is. A step without finite forces raises rather than scores, so a broken
chain stops the run instead of training on NaN.

With a trip penalty (:func:`build_reward_fns`), each reward loses it once
for every over-current trip: the foil's feedback ends with the run's
trips so far, and a trip is taken off at the first step the count shows
it.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Topics
from experiments.foil_control.setup_v1.optimum import lift_to_drag
from flowgames.environment.state import FlowGamesEnvironmentState


def reward_lift_to_drag(state: FlowGamesEnvironmentState) -> float:
    """The latest lift over drag, drag floored at 1 mN.

    Args:
        state: The environment's state, holding the load cell's latest
            ``[lift, drag]`` in mN.

    Returns:
        Lift over drag.

    Raises:
        ValueError: If no forces have arrived, or they are not finite.
    """
    forces = state.latest_measurements.get(Topics.LOADCELL_FORCES)
    if forces is None:
        raise ValueError(
            f"lift_to_drag needs the load cell's forces on "
            f"{Topics.LOADCELL_FORCES!r}, but none have arrived."
        )
    lift, drag = (float(force) for force in np.asarray(forces, dtype=float))
    if not (math.isfinite(lift) and math.isfinite(drag)):
        raise ValueError(
            f"lift_to_drag needs finite forces, got lift {lift} and drag "
            f"{drag} mN."
        )
    return lift_to_drag(lift, drag)


_Reward = Callable[[FlowGamesEnvironmentState], float]


def _trips(state: FlowGamesEnvironmentState) -> float:
    """The run's over-current trips so far, all joints together.

    Args:
        state: The environment's state, holding the foil's latest
            feedback: its joint angles, then the trips.

    Returns:
        The trips.

    Raises:
        ValueError: If no foil feedback has arrived.
    """
    feedback = state.latest_measurements.get(Topics.FOIL_JOINT_ANGLES)
    if feedback is None:
        raise ValueError(
            f"The trip penalty needs the foil's feedback on "
            f"{Topics.FOIL_JOINT_ANGLES!r}, but none has arrived."
        )
    return float(np.asarray(feedback, dtype=float)[-1])


def _less_trips(reward: _Reward, trip_penalty: float) -> _Reward:
    """``reward`` less ``trip_penalty`` for each trip new since its last step.

    Args:
        reward: The reward to penalise.
        trip_penalty: Taken off for each new trip.

    Returns:
        The penalised reward, which remembers the trips it has taken off.
    """
    taken_off = 0.0

    def penalised(state: FlowGamesEnvironmentState) -> float:
        nonlocal taken_off
        score = reward(state)
        trips = _trips(state)
        new = max(trips - taken_off, 0.0)
        taken_off = max(trips, taken_off)
        return score - trip_penalty * new

    return penalised


def build_reward_fns(*, trip_penalty: float = 0.0) -> dict[str, _Reward]:
    """The reward registry, each reward less ``trip_penalty`` per new trip.

    Args:
        trip_penalty: Taken off a step's reward for each over-current trip
            new since the last step; 0 leaves the rewards as they are, the
            foil's feedback unread.

    Returns:
        A fresh registry: a penalised reward remembers the trips it has
        taken off, so each run builds its own.

    Raises:
        ValueError: If ``trip_penalty`` is negative or not finite.
    """
    if not (math.isfinite(trip_penalty) and trip_penalty >= 0.0):
        raise ValueError(
            f"trip_penalty must be finite and at least 0, got {trip_penalty}."
        )
    rewards: dict[str, _Reward] = {"lift_to_drag": reward_lift_to_drag}
    if trip_penalty == 0.0:
        return rewards
    return {
        mode: _less_trips(reward, trip_penalty)
        for mode, reward in rewards.items()
    }


# The registry without a trip penalty.
reward_fns: dict[str, _Reward] = build_reward_fns()

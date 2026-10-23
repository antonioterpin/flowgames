"""Reward function registry for foil_control (setup_v1).

``lift_to_drag`` scores a step by the load cell's lift over its drag, drag
floored at 1 mN, through the very function the offline optimum scores
poses with: the reward and the known answer agree on what lift over drag
is. A step without finite forces raises rather than scores, so a broken
chain stops the run instead of training on NaN.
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


reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]] = {
    "lift_to_drag": reward_lift_to_drag,
}

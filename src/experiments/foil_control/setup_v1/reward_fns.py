"""Reward functions for measured foil forces."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Topics
from experiments.foil_control.setup_v1.metrics import lift_to_drag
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
    if not (np.isfinite(lift) and np.isfinite(drag)):
        raise ValueError(
            f"lift_to_drag needs finite forces, got lift {lift} and drag "
            f"{drag} mN."
        )
    return lift_to_drag(lift, drag)


reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]] = {
    "lift_to_drag": reward_lift_to_drag,
}

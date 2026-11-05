"""Reward functions for measured foil forces."""

from __future__ import annotations

from collections.abc import Callable

import goggles as gg
import numpy as np

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Topics
from experiments.foil_control.setup_v1.metrics import lift_to_drag
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.filters import StdFilter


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


def reward_lift_to_drag_std(state: FlowGamesEnvironmentState) -> float:
    """Return rolling L/D fluctuation after a five-step moving average.

    The population deviation covers the last 100 smoothed rewards, using
    available samples until full. Filter history belongs to this environment
    and restarts on the first reward of each episode.

    Args:
        state: Environment state with the load-cell forces and agent history.

    Returns:
        Standard deviation of smoothed L/D, zero for the first sample.
    """
    ratio = np.asarray(reward_lift_to_drag(state), dtype=float)
    key = "lift_to_drag_std_filter"
    # Episode reset clears the agent's last delivered observation.
    if key not in state.extra or not state.agents[Agents.AGENT_0].observation:
        state.extra[key] = gg.filters.ConcatFilter(
            [gg.filters.AverageFilter(5), StdFilter(100)]
        )
    return float(state.extra[key](ratio))


reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]] = {
    "lift_to_drag": reward_lift_to_drag,
    "lift_to_drag_std": reward_lift_to_drag_std,
}

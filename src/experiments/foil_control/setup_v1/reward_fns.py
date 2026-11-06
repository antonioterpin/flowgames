"""Reward functions for measured foil forces."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import goggles as gg
import numpy as np

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Topics
from experiments.foil_control.setup_v1.metrics import lift_to_drag
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.filters import StdFilter


def _forces(state: FlowGamesEnvironmentState) -> tuple[float, float]:
    """Read finite lift and drag in mN for every foil reward."""
    forces = state.latest_measurements.get(Topics.LOADCELL_FORCES)
    if forces is None:
        raise ValueError(
            f"Foil rewards need the load cell's forces on "
            f"{Topics.LOADCELL_FORCES!r}, but none have arrived."
        )
    lift, drag = (float(force) for force in np.asarray(forces, dtype=float))
    if not (np.isfinite(lift) and np.isfinite(drag)):
        raise ValueError(
            f"Foil rewards need finite forces, got lift {lift} and drag "
            f"{drag} mN."
        )
    return lift, drag


def reward_lift_to_drag(state: FlowGamesEnvironmentState) -> float:
    """Return measured lift over drag, with drag floored at 1 mN."""
    return lift_to_drag(*_forces(state))


def reward_lift_max(state: FlowGamesEnvironmentState) -> float:
    """Maximize measured lift in mN."""
    return _forces(state)[0]


def reward_drag_min(state: FlowGamesEnvironmentState) -> float:
    """Maximize negative measured drag in mN to minimize drag."""
    return -_forces(state)[1]


def reward_lift_to_drag_std(
    state: FlowGamesEnvironmentState,
    *,
    average_readings: int,
    window_readings: int,
    minimize: bool = False,
) -> float:
    """Return rolling L/D fluctuation after a moving average.

    Both windows use available samples until full. Filter history belongs to
    this environment and restarts on the first reward of each episode.

    Args:
        state: Environment state with the load-cell forces and agent history.
        average_readings: Reward samples in the preliminary moving average.
        window_readings: Smoothed rewards in the standard-deviation window.
        minimize: Negate the fluctuation reward to minimize it.

    Returns:
        Signed standard deviation of smoothed L/D, zero for the first sample.
    """
    ratio = np.asarray(reward_lift_to_drag(state), dtype=float)
    key = "lift_to_drag_std_filter"
    # Episode reset clears the agent's last delivered observation.
    if key not in state.extra or not state.agents[Agents.AGENT_0].observation:
        state.extra[key] = gg.filters.ConcatFilter(
            [
                gg.filters.AverageFilter(average_readings),
                StdFilter(window_readings),
            ]
        )
    spread = float(state.extra[key](ratio))
    return -spread if minimize else spread


def build_reward_fns(
    config: Mapping[str, Any],
) -> dict[str, Callable[[FlowGamesEnvironmentState], float]]:
    """Build the reward registry from this run's Hydra settings.

    Args:
        config: Reward settings containing both filter window lengths.

    Returns:
        Reward callables with the configured window lengths.

    Raises:
        ValueError: If a window length is not a positive integer.
    """
    for name in ("average_readings", "window_readings"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"reward.{name} must be a positive integer")
    return {
        "lift_to_drag": reward_lift_to_drag,
        "lift_max": reward_lift_max,
        "drag_min": reward_drag_min,
        "lift_to_drag_std": partial(
            reward_lift_to_drag_std,
            average_readings=config["average_readings"],
            window_readings=config["window_readings"],
        ),
        "lift_to_drag_std_min": partial(
            reward_lift_to_drag_std,
            average_readings=config["average_readings"],
            window_readings=config["window_readings"],
            minimize=True,
        ),
    }

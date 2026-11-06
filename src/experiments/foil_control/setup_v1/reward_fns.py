"""Reward functions for measured foil forces."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from numbers import Real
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


def _reward_std(
    state: FlowGamesEnvironmentState,
    *,
    reward_fn: Callable[[FlowGamesEnvironmentState], float],
    history_key: str,
    average_readings: int,
    window_readings: int,
    minimize: bool,
) -> float:
    """Return rolling reward fluctuation after a moving average.

    Both windows use available samples until full. Filter history belongs to
    this environment and restarts on the first reward of each episode.

    Args:
        state: Environment state with the load-cell forces and agent history.
        reward_fn: Scalar reward whose fluctuations are measured.
        history_key: Separate filter history for this reward mode.
        average_readings: Reward samples in the preliminary moving average.
        window_readings: Smoothed rewards in the standard-deviation window.
        minimize: Negate the fluctuation reward to minimize it.

    Returns:
        Signed standard deviation, zero for the first sample.
    """
    value = np.asarray(reward_fn(state), dtype=float)
    # Episode reset clears the agent's last delivered observation.
    if (
        history_key not in state.extra
        or not state.agents[Agents.AGENT_0].observation
    ):
        state.extra[history_key] = gg.filters.ConcatFilter(
            [
                gg.filters.AverageFilter(average_readings),
                StdFilter(window_readings),
            ]
        )
    spread = float(state.extra[history_key](value))
    return -spread if minimize else spread


def reward_drag_min_lift_constrained(
    state: FlowGamesEnvironmentState,
    *,
    target_mn: float,
    tolerance_pct: float,
    weight: float,
    penalty: str,
    huber_delta_mn: float,
) -> float:
    """Penalize drag and lift deviations outside a percentage target band."""
    lift, drag = _forces(state)
    half_width = abs(target_mn) * tolerance_pct / 100.0
    violation = max(abs(lift - target_mn) - half_width, 0.0)
    cost = violation
    if penalty == "huber":
        quadratic = min(violation, huber_delta_mn)
        cost = 0.5 * quadratic**2 + huber_delta_mn * (violation - quadratic)
    return -drag - weight * cost


def _constrained_drag_reward(
    config: Mapping[str, Any],
) -> Callable[[FlowGamesEnvironmentState], float]:
    """Validate the target band and bind the soft lift constraint."""
    numeric = {}
    for name in ("target_mn", "tolerance_pct", "weight", "huber_delta_mn"):
        value = config.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(float(value))
        ):
            raise ValueError(f"reward.lift_constraint.{name} must be finite")
        numeric[name] = float(value)
    for name in ("tolerance_pct", "weight"):
        if numeric[name] < 0:
            raise ValueError(
                f"reward.lift_constraint.{name} must be nonnegative"
            )
    if numeric["huber_delta_mn"] <= 0:
        raise ValueError(
            "reward.lift_constraint.huber_delta_mn must be positive"
        )
    penalty = config.get("penalty")
    if penalty not in ("linear", "huber"):
        raise ValueError(
            "reward.lift_constraint.penalty must be linear or huber"
        )
    return partial(reward_drag_min_lift_constrained, penalty=penalty, **numeric)


def build_reward_fns(
    config: Mapping[str, Any],
) -> dict[str, Callable[[FlowGamesEnvironmentState], float]]:
    """Build the reward registry from this run's Hydra settings.

    Args:
        config: Filter windows and optional soft lift constraint settings.

    Returns:
        Reward callables with the configured window lengths.

    Raises:
        ValueError: If filter windows or constraint settings are invalid.
    """
    for name in ("average_readings", "window_readings"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"reward.{name} must be a positive integer")
    rewards: dict[str, Callable[[FlowGamesEnvironmentState], float]] = {
        "lift_to_drag": reward_lift_to_drag,
        "lift_max": reward_lift_max,
        "drag_min": reward_drag_min,
    }
    for name, reward_fn, minimize in (
        ("lift_to_drag_std", reward_lift_to_drag, False),
        ("lift_to_drag_std_min", reward_lift_to_drag, True),
        ("lift_std_min", reward_lift_max, True),
        ("drag_std_min", reward_drag_min, True),
    ):
        rewards[name] = partial(
            _reward_std,
            reward_fn=reward_fn,
            history_key=f"{name}_filter",
            average_readings=config["average_readings"],
            window_readings=config["window_readings"],
            minimize=minimize,
        )
    if "lift_constraint" in config:
        rewards["drag_min_lift_constrained"] = _constrained_drag_reward(
            config["lift_constraint"]
        )
    return rewards

"""Mean, fluctuation and constrained objectives for a lift/drag pair."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from numbers import Real
from typing import Any

import goggles as gg
import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.filters import StdFilter
from flowgames.validation import is_number

ForceReader = Callable[[FlowGamesEnvironmentState], tuple[float, float]]


def _reward_std(
    state: FlowGamesEnvironmentState,
    *,
    reward_fn: Callable[[FlowGamesEnvironmentState], float],
    history_key: str,
    average_readings: int,
    window_readings: int,
    minimize: bool,
    agent_id: str,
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
        agent_id: Agent whose completed deliveries mark the episode boundary.

    Returns:
        Signed standard deviation, zero for the first sample.
    """
    value = np.asarray(reward_fn(state), dtype=float)
    # Empty policy inputs still count as completed deliveries.
    agent = state.agents[agent_id]
    if history_key not in state.extra or (
        agent.n_observations == 0 and not agent.observation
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
    read_forces: ForceReader,
    target_mn: float,
    tolerance_pct: float,
    weight: float,
    penalty: str,
    huber_delta_mn: float,
) -> float:
    """Penalize drag and lift deviations outside a percentage target band."""
    lift, drag = read_forces(state)
    half_width = abs(target_mn) * tolerance_pct / 100.0
    violation = max(abs(lift - target_mn) - half_width, 0.0)
    cost = violation
    if penalty == "huber":
        quadratic = min(violation, huber_delta_mn)
        cost = 0.5 * quadratic**2 + huber_delta_mn * (violation - quadratic)
    return -drag - weight * cost


def _constrained_drag_reward(
    config: Mapping[str, Any],
    read_forces: ForceReader,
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
    return partial(
        reward_drag_min_lift_constrained,
        read_forces=read_forces,
        penalty=penalty,
        **numeric,
    )


def build_force_reward_fns(
    config: Mapping[str, Any],
    *,
    read_forces: ForceReader,
    agent_id: str,
    min_drag: float,
    history_prefix: str,
) -> dict[str, Callable[[FlowGamesEnvironmentState], float]]:
    """Build the reward registry from this run's Hydra settings.

    Args:
        config: Filter windows and optional soft lift constraint settings.
        read_forces: Selected lift and drag in consistent force units.
        agent_id: Agent whose delivery counter restarts each episode.
        min_drag: Positive drag denominator floor in the same force units.
        history_prefix: Namespace separating independent force selections.

    Returns:
        Reward callables with the configured window lengths.

    Raises:
        ValueError: If filter windows or constraint settings are invalid.
    """
    for name in ("average_readings", "window_readings"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"reward.{name} must be a positive integer")
    if not is_number(min_drag) or min_drag <= 0:
        raise ValueError("min_drag must be finite and positive")

    def reward_lift_to_drag(state: FlowGamesEnvironmentState) -> float:
        lift, drag = read_forces(state)
        return lift / max(drag, min_drag)

    def reward_lift_max(state: FlowGamesEnvironmentState) -> float:
        return read_forces(state)[0]

    def reward_drag_min(state: FlowGamesEnvironmentState) -> float:
        return -read_forces(state)[1]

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
            history_key=f"{history_prefix}:{name}",
            agent_id=agent_id,
            average_readings=config["average_readings"],
            window_readings=config["window_readings"],
            minimize=minimize,
        )
    if "lift_constraint" in config:
        rewards["drag_min_lift_constrained"] = _constrained_drag_reward(
            config["lift_constraint"], read_forces
        )
    return rewards

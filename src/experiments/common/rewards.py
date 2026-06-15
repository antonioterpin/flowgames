"""Shared reward functions for FlowGames experiments.

This module provides reusable reward functions commonly used across experiments.
"""

from __future__ import annotations

from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.utils import to_scalar


def reward_zero(
    state: FlowGamesEnvironmentState,
) -> float:
    """Constant zero reward for teams that are present but not optimised."""
    return 0.0


def reward_drag_reduction(
    state: FlowGamesEnvironmentState,
    *,
    torque_topic: str,
    reference_key: str | None = None,
) -> float:
    """Reward function that encourages reduction in the torque measurement.

    Args:
        state: Environment state containing measurements and extra context.
        torque_topic: The topic key for the current filtered torque measurement.
        reference_key: The key in state.extra where the reference torque is
        stored.
            If None, uses 0.0 as reference (equivalent to raw torque).
            If provided, must exist in state.extra.

    Returns:
        float: Reward value (positive when current torque is lower than
        reference).

    Raises:
        KeyError: If reference_key is provided but not found in state.extra.
    """
    current = state.latest_measurements.get(torque_topic, 0.0)
    current = to_scalar(current)

    if reference_key is None:
        reference = 0.0
    else:
        if reference_key not in state.extra:
            raise KeyError(
                f"Reference key '{reference_key}' not found in state.extra. "
                f"Available keys: {list(state.extra.keys())}"
            )
        reference = float(state.extra[reference_key])

    return reference - current


def reward_drag_increase(
    state: FlowGamesEnvironmentState,
    *,
    torque_topic: str,
    reference_key: str | None = None,
) -> float:
    """Reward function that encourages increase in the torque measurement.

    Inverse of reward_drag_reduction.

    Args:
        state: Environment state containing measurements and extra context.
        torque_topic: The topic key for the current filtered torque measurement.
        reference_key: The key in state.extra where the reference torque is
        stored.
            If None, uses 0.0 as reference (equivalent to raw torque).
            If provided, must exist in state.extra.

    Returns:
        float: Reward value (positive when current torque is higher than
        reference).

    Raises:
        KeyError: If reference_key is provided but not found in state.extra.
    """
    return -reward_drag_reduction(
        state,
        torque_topic=torque_topic,
        reference_key=reference_key,
    )

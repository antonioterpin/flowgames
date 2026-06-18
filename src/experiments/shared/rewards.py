"""Shared reward functions for FlowGames experiments.

This module provides reusable reward functions commonly used across experiments.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.utils import to_scalar


def reward_zero(
    state: FlowGamesEnvironmentState,
) -> float:
    """Constant zero reward for teams that are present but not optimised.

    Args:
        state: Environment state (unused; present for the reward signature).

    Returns:
        Always ``0.0``.
    """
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
        torque_topic: The topic key for the current filtered torque
            measurement.
        reference_key: The key in state.extra where the reference torque is
            stored. If None, uses 0.0 as reference (equivalent to raw
            torque). If provided, must exist in state.extra.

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
        torque_topic: The topic key for the current filtered torque
            measurement.
        reference_key: The key in state.extra where the reference torque is
            stored. If None, uses 0.0 as reference (equivalent to raw
            torque). If provided, must exist in state.extra.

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


def make_replay_tracking_reward(
    expected: np.ndarray,
    *,
    feedback_topic: str,
    agent_id: str,
    scale: float = 1.0,
) -> Callable[[FlowGamesEnvironmentState], float]:
    """Reward scoring how closely the replayed feedback tracks ``expected``.

    ``expected`` is the per-step normalized command sequence, shape
    ``(T, n_motors)``. At step ``k`` (the agent's ``n_steps``, clamped to the
    last frame past the end) the reward is
    ``-mean|feedback / scale - expected[k]|``. An ideal sim tracker returns the
    applied command as feedback, so a faithful replay scores ~0 every step;
    any pipeline break (motor-id mapping, command scaling, timing) drives it
    negative.

    Args:
        expected: Per-step normalized command sequence, shape
            ``(T, n_motors)``.
        feedback_topic: Topic key of the measured feedback to compare
            against ``expected``.
        agent_id: Agent whose ``n_steps`` selects the expected frame.
        scale: Divisor applied to the measured feedback before comparison.

    Returns:
        A reward callable mapping an environment state to the negative mean
        absolute tracking error for the current step.
    """
    expected = np.asarray(expected, dtype=float)

    def reward(state: FlowGamesEnvironmentState) -> float:
        """Score the replayed feedback against the expected command.

        Args:
            state: Environment state with the agent's step count and the
                latest measurements.

        Returns:
            Negative mean absolute error between the scaled feedback and the
            expected command for the current step, or ``0.0`` when the
            feedback shape does not match ``expected``.
        """
        agent = state.agents.get(agent_id)
        step = int(agent.n_steps) if agent is not None else 0
        idx = min(step, len(expected) - 1)
        measured = np.asarray(
            state.latest_measurements.get(feedback_topic, []), dtype=float
        ).reshape(-1)
        if measured.size != expected.shape[1]:
            return 0.0
        return -float(np.mean(np.abs(measured / scale - expected[idx])))

    return reward

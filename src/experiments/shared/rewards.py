"""Shared reward functions for FlowGames experiments.

This module provides reusable reward functions commonly used across experiments.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence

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


def make_lift_to_drag_reward(
    *,
    feedback_topic: str,
    agent_id: str,
    lift_indices: Sequence[int],
    drag_indices: Sequence[int],
    error_index: int,
    window_steps: int,
    min_drag: float,
    lift_sign: float = 1.0,
    drag_sign: float = 1.0,
) -> Callable[[FlowGamesEnvironmentState], float]:
    """Reward the lift-to-drag ratio over the last ``window_steps`` steps.

    Each call reads the latest feedback sample, adds the sum of its lift
    and the sum of its drag to the window, and returns
    ``mean(lift) / max(mean(drag), min_drag)``. A sample whose error flag
    is set, or with a NaN force, is left out; forces the sample does not
    hold count as 0. The window empties when the agent's step count drops,
    which happens when a new episode starts. Before any valid sample the
    reward is 0.

    Args:
        feedback_topic: Topic key of the feedback in the latest
            measurements.
        agent_id: Agent whose ``n_steps`` marks the episode.
        lift_indices: Feedback indices of the lift forces.
        drag_indices: Feedback indices of the drag forces.
        error_index: Feedback index of the flag marking invalid forces.
        window_steps: Number of steps the means are taken over.
        min_drag: Lower bound on the drag mean, so the ratio stays finite.
        lift_sign: Factor on the measured lift, 1 or -1.
        drag_sign: Factor on the measured drag, 1 or -1.

    Returns:
        A reward callable mapping an environment state to the ratio.

    Raises:
        ValueError: If ``window_steps`` is below 1 or ``min_drag`` is not
            positive.
    """
    if window_steps < 1:
        raise ValueError(
            f"window_steps must be at least 1, got {window_steps}."
        )
    if not min_drag > 0:
        raise ValueError(f"min_drag must be positive, got {min_drag}.")
    window: deque[tuple[float, float]] = deque(maxlen=window_steps)
    last_step = -1

    def _force_sum(sample: np.ndarray, indices: Sequence[int]) -> float:
        return float(sum(sample[i] for i in indices if i < sample.size))

    def reward(state: FlowGamesEnvironmentState) -> float:
        """Add the latest sample to the window and return the ratio.

        Args:
            state: Environment state with the agent's step count and the
                latest feedback.

        Returns:
            The windowed lift-to-drag ratio, or 0 for an empty window.
        """
        nonlocal last_step
        agent = state.agents.get(agent_id)
        step = int(agent.n_steps) if agent is not None else 0
        if step < last_step:
            window.clear()
        last_step = step
        sample = np.asarray(
            state.latest_measurements.get(feedback_topic, []), dtype=float
        ).ravel()
        flagged = error_index < sample.size and sample[error_index] >= 0.5
        lift = lift_sign * _force_sum(sample, lift_indices)
        drag = drag_sign * _force_sum(sample, drag_indices)
        if not flagged and math.isfinite(lift) and math.isfinite(drag):
            window.append((lift, drag))
        if not window:
            return 0.0
        mean_lift = sum(w[0] for w in window) / len(window)
        mean_drag = sum(w[1] for w in window) / len(window)
        return mean_lift / max(mean_drag, min_drag)

    return reward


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

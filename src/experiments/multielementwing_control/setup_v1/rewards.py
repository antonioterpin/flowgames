"""Windowed lift-to-drag reward for multielementwing feedback."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.validation import is_number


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
    hold count as 0. Invalid readings occupy a slot but do not contribute
    to the means, so old forces expire after ``window_steps`` deliveries.
    A bootstrap observation or a drop in step count empties the window.
    Before any valid sample the reward is 0.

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
        ValueError: If the window is not a positive integer, the drag
            floor is not finite and positive, or a sign is not 1 or -1.
    """
    if (
        isinstance(window_steps, bool)
        or not isinstance(window_steps, int)
        or window_steps < 1
    ):
        raise ValueError(
            f"window_steps must be at least 1, got {window_steps}."
        )
    if not is_number(min_drag) or min_drag <= 0:
        raise ValueError(
            f"min_drag must be finite and positive, got {min_drag}."
        )
    for name, sign in (("lift_sign", lift_sign), ("drag_sign", drag_sign)):
        if not is_number(sign) or sign not in (-1.0, 1.0):
            raise ValueError(f"{name} must be 1 or -1, got {sign}.")
    window: deque[tuple[float, float] | None] = deque(maxlen=window_steps)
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
        if step < last_step or (
            step == 0
            and agent is not None
            and agent.n_observations == 0
            and not agent.observation
        ):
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
        else:
            window.append(None)
        valid = [sample for sample in window if sample is not None]
        if not valid:
            return 0.0
        mean_lift = sum(w[0] for w in valid) / len(valid)
        mean_drag = sum(w[1] for w in valid) / len(valid)
        return mean_lift / max(mean_drag, min_drag)

    return reward

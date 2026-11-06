"""Observation filter for the multielementwing_control filter bank.

The filter bank applies the filter to every multielementwing feedback
sample and publishes the latest result as the agent's observation: the
applied pose and the lift and drag of the active elements ``1..n``. On the
setup a feedback sample has the 25 values of ``FEEDBACK_NAMES``; in
simulation it echoes the last command and has no forces, which are then
observed as 0.

The number of active elements ``n`` is the experiment's
``active_elements``; the setup parks the other elements and reports their
coordinates as 0.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from flowgames.actuation.multielementwing.feedback import FEEDBACK_NAMES

# Elements of the setup, and the fewest the setup runs with.
N_ELEMENTS: int = 4
MIN_ACTIVE_ELEMENTS: int = 2


def check_active_elements(active_elements: int) -> int:
    """Check the number of active elements.

    Args:
        active_elements: Number of elements the agent commands, counted
            from element 1.

    Returns:
        ``active_elements``, unchanged.

    Raises:
        ValueError: If it is not an integer from 2 to 4.
    """
    if (
        isinstance(active_elements, bool)
        or not isinstance(active_elements, int)
        or not MIN_ACTIVE_ELEMENTS <= active_elements <= N_ELEMENTS
    ):
        raise ValueError(
            f"active_elements must be an integer from {MIN_ACTIVE_ELEMENTS} "
            f"to {N_ELEMENTS}, got {active_elements!r}."
        )
    return active_elements


def pose_names(active_elements: int) -> tuple[str, ...]:
    """Pose coordinates of the active elements, ``x1 y1 t1 ... tn``.

    Args:
        active_elements: Number of active elements.

    Returns:
        Three names per element, in feedback order.
    """
    return FEEDBACK_NAMES[: 3 * check_active_elements(active_elements)]


def force_names(active_elements: int) -> tuple[str, ...]:
    """Load-cell forces of the active elements, ``L1 D1 ... Ln Dn``.

    Args:
        active_elements: Number of active elements.

    Returns:
        Two names per element, in feedback order.
    """
    first = FEEDBACK_NAMES.index("L1")
    return FEEDBACK_NAMES[
        first : first + 2 * check_active_elements(active_elements)
    ]


def observation_names(active_elements: int) -> tuple[str, ...]:
    """The observation: the pose, then the forces of the active elements.

    Args:
        active_elements: Number of active elements.

    Returns:
        Five names per element.
    """
    return pose_names(active_elements) + force_names(active_elements)


def _select(sample: np.ndarray, indices: list[int]) -> np.ndarray:
    """Values of ``sample`` at ``indices``; NaN where the sample ends.

    Args:
        sample: One flat feedback sample.
        indices: Feedback indices to read.

    Returns:
        One value per index.
    """
    return np.array(
        [sample[i] if i < sample.size else np.nan for i in indices],
        dtype=float,
    )


def observation_filter_factory(
    active_elements: int,
) -> Callable[[Any], np.ndarray]:
    """Create an observation filter with its own force memory.

    The filter maps one feedback sample to
    ``observation_names(active_elements)``. A pose value the sample does
    not hold is 0. A missing or nonfinite force repeats the last finite
    value of its channel. An ADC error flag holds all forces. Before the
    first valid sample each force is 0, so the observation is finite.
    ``None``, the filter bank's call at episode start, clears force memory
    and gives zeros.

    Args:
        active_elements: Number of active elements.

    Returns:
        The filter.
    """
    pose_indices = [
        FEEDBACK_NAMES.index(name) for name in pose_names(active_elements)
    ]
    force_indices = [
        FEEDBACK_NAMES.index(name) for name in force_names(active_elements)
    ]
    error_index = FEEDBACK_NAMES.index("adc_error")
    size = len(pose_indices) + len(force_indices)
    last_forces = np.zeros(len(force_indices))

    def observation_filter(value: Any) -> np.ndarray:
        """Select the pose and forces of the active elements from a sample.

        Args:
            value: A feedback sample, or None at episode start.

        Returns:
            Five observation values per active element.
        """
        if value is None:
            last_forces.fill(0.0)
            return np.zeros(size)
        sample = np.asarray(value, dtype=float).ravel()
        pose = np.nan_to_num(
            _select(sample, pose_indices), nan=0.0, posinf=0.0, neginf=0.0
        )
        forces = _select(sample, force_indices)
        flagged = error_index < sample.size and sample[error_index] >= 0.5
        if not flagged:
            valid = np.isfinite(forces)
            last_forces[valid] = forces[valid]
        return np.concatenate([pose, last_forces])

    return observation_filter

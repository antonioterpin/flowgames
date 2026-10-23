"""Observation filter for the multielementwing_control filter bank.

The filter bank applies the filter to every multielementwing feedback
sample and publishes the latest result as the agent's observation: the
applied pose and the lift and drag of elements 1 and 2. On the setup a
feedback sample has the 25 values of ``FEEDBACK_NAMES``; in simulation it
echoes the last command (6 or 12 values) and has no forces, which are
then observed as 0.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from flowgames.actuation.hw.multielementwing.actuator import FEEDBACK_NAMES

POSE_NAMES: tuple[str, ...] = ("x1", "y1", "t1", "x2", "y2", "t2")
FORCE_NAMES: tuple[str, ...] = ("L1", "D1", "L2", "D2")
OBSERVATION_NAMES: tuple[str, ...] = POSE_NAMES + FORCE_NAMES

_POSE_INDICES = [FEEDBACK_NAMES.index(name) for name in POSE_NAMES]
_FORCE_INDICES = [FEEDBACK_NAMES.index(name) for name in FORCE_NAMES]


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


def observation_filter_factory() -> Callable[[Any], np.ndarray]:
    """Create an observation filter with its own force memory.

    The filter maps one feedback sample to ``OBSERVATION_NAMES``. A pose
    value the sample does not hold is 0. A force that is NaN (an ADC
    error) or missing repeats the last finite value of its channel, 0
    before the first one, so the observation is always finite. ``None``,
    the filter bank's call at episode start, gives zeros.

    Returns:
        The filter.
    """
    last_forces = np.zeros(len(FORCE_NAMES))

    def observation_filter(value: Any) -> np.ndarray:
        """Select the pose and forces of elements 1 and 2 from one sample.

        Args:
            value: A feedback sample, or None at episode start.

        Returns:
            The 10 observation values.
        """
        if value is None:
            return np.zeros(len(OBSERVATION_NAMES))
        sample = np.asarray(value, dtype=float).ravel()
        pose = np.nan_to_num(_select(sample, _POSE_INDICES), nan=0.0)
        forces = _select(sample, _FORCE_INDICES)
        valid = np.isfinite(forces)
        last_forces[valid] = forces[valid]
        return np.concatenate([pose, last_forces])

    return observation_filter

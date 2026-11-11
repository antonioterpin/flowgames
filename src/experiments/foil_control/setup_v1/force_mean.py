"""Cumulative force estimates for one episode's ratio objective."""

from collections.abc import Callable
from typing import Any

import numpy as np


def force_mean_filter() -> Callable[[Any], np.ndarray]:
    """Create a filter publishing [mean lift, mean drag, sample count].

    Every input force pair has equal weight. None clears the history at
    episode start; reset-time reference samples never seed these means.

    Returns:
        A callable accepting finite lift/drag pairs in mN or None.
    """
    count = 0
    mean = np.zeros(2, dtype=float)

    def update(value: Any) -> np.ndarray:
        nonlocal count
        if value is None:
            count = 0
            mean.fill(0.0)
        else:
            pair = np.asarray(value, dtype=float)
            if pair.shape != (2,) or not np.isfinite(pair).all():
                raise ValueError("Force means require finite lift and drag")
            count += 1
            mean[:] += (pair - mean) / count
        return np.array([*mean, count], dtype=float)

    return update

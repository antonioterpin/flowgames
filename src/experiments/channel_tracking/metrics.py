"""Compute absolute and relative episode tracking errors."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def tracking_score(
    trace: ArrayLike,
    dt: float,
    targets: ArrayLike,
    *,
    normalization_speed: float | None = None,
) -> dict[str, Any]:
    """Average spatial RMS, with a common speed scale for zero targets."""
    trace = np.asarray(trace, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if (
        trace.ndim != 2
        or trace.shape[1] < 2
        or not len(trace)
        or targets.shape != (len(trace),)
        or np.any(targets < 0)
        or not np.isfinite(trace).all()
        or not np.isfinite(targets).all()
        or dt <= 0
    ):
        raise ValueError("Tracking needs finite errors and nonnegative targets")
    if normalization_speed is None:
        if np.any(targets == 0):
            raise ValueError(
                "Zero targets require a positive normalization speed"
            )
        scales = targets
    else:
        if not np.isfinite(normalization_speed) or normalization_speed <= 0:
            raise ValueError("Normalization speed must be finite and positive")
        scales = np.full_like(targets, normalization_speed)
    duration = (trace.shape[1] - 1) * dt
    errors = trace[:, 1:].mean(axis=1)
    return dict(
        horizon_s=len(trace) * duration,
        mean_rms=float(errors.mean()),
        mean_relative_rms=float((errors / scales).mean()),
        normalization_speed_m_s=normalization_speed,
        by_target=[
            dict(
                target_center_speed_m_s=float(value),
                duration_s=float(np.sum(targets == value) * duration),
                mean_rms=float(errors[targets == value].mean()),
                mean_relative_rms=float(
                    (errors[targets == value] / scales[targets == value]).mean()
                ),
            )
            for value in np.unique(targets)
        ],
    )

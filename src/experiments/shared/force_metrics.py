"""Force statistics shared by experiments and search reports."""

import numpy as np

DRAG_FLOOR_MN = 1.0


def lift_to_drag(
    lift_mn: float, drag_mn: float, *, min_drag: float = DRAG_FLOOR_MN
) -> float:
    """Compute lift-to-drag with a positive drag floor, in mN."""
    return lift_mn / max(drag_mn, min_drag)


def force_statistics(
    forces: np.ndarray, *, min_drag: float = DRAG_FLOOR_MN
) -> dict[str, float]:
    """Summarize finite lift/drag pairs in mN and their floored ratios.

    Args:
        forces: Rows of lift and drag readings.
        min_drag: Positive drag denominator floor in mN.

    Returns:
        Reading count, means and population standard deviations.
        Empty input has a zero count and NaN statistics.
    """
    pairs = np.asarray(forces, dtype=float).reshape(-1, 2)
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    values = {
        "lift_mn": pairs[:, 0],
        "drag_mn": pairs[:, 1],
        "lift_to_drag": pairs[:, 0] / np.maximum(pairs[:, 1], min_drag),
    }
    scores = {"n_readings": float(len(pairs))}
    for name, samples in values.items():
        spread = (
            name.replace("_mn", "_std_mn")
            if name.endswith("_mn")
            else name + "_std"
        )
        scores[name] = float(samples.mean()) if len(samples) else np.nan
        scores[spread] = float(samples.std()) if len(samples) else np.nan
    return scores

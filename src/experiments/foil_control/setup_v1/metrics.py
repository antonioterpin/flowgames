"""Force objectives shared by foil agents and reports."""

import numpy as np

DRAG_FLOOR_MN = 1.0


def lift_to_drag(lift_mn: float, drag_mn: float) -> float:
    """Compute lift-to-drag with a positive drag floor, in mN."""
    return lift_mn / max(drag_mn, DRAG_FLOOR_MN)


def force_statistics(forces: np.ndarray) -> dict[str, float]:
    """Summarize finite lift/drag pairs in mN and their floored ratios.

    Args:
        forces: Rows of lift and drag readings.

    Returns:
        Reading count, means and population standard deviations.
        Empty input has a zero count and NaN statistics.
    """
    pairs = np.asarray(forces, dtype=float).reshape(-1, 2)
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    values = {
        "lift_mn": pairs[:, 0],
        "drag_mn": pairs[:, 1],
        "lift_to_drag": pairs[:, 0] / np.maximum(pairs[:, 1], DRAG_FLOOR_MN),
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


def force_reference_metrics(samples: list) -> dict[str, float]:
    """Aggregate finite lift/drag pairs into a measured neutral reference."""
    rows = np.asarray(samples, dtype=float)
    if not len(rows):
        raise ValueError("No finite force readings collected for the reference")
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise ValueError("Force reference needs lift/drag pairs")
    statistics = force_statistics(rows)
    if not statistics["n_readings"]:
        raise ValueError("No finite force readings collected for the reference")
    return {
        f"force_reference_{key}": value
        for key, value in statistics.items()
        if key == "n_readings" or key.endswith("_mn")
    }

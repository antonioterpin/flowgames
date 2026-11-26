"""True-state control metrics and paired percentage-point comparisons."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import Objective


def score(
    trace: NDArray[np.floating],
    commands: NDArray[np.floating],
    dt: float,
    bounds: NDArray[np.floating],
    objective: Objective,
) -> dict[str, Any]:
    """Score a complete true-RMS trajectory at PDE time resolution.

    Args:
        trace: Interval rows including both endpoints of each interval.
        commands: Held broad and correction commands per interval.
        dt: PDE step duration.
        bounds: Positive actuator limits.
        objective: Tolerance, hold duration and effort penalty.

    Returns:
        Cost and usable-time fractions, settling and effort diagnostics.

    Raises:
        ValueError: If the trajectory is nonfinite, discontinuous or malformed.
    """
    trace = np.asarray(trace, dtype=float)
    if (
        trace.ndim != 2
        or not len(trace)
        or trace.shape[1] < 2
        or commands.shape != (len(trace), len(bounds))
        or len(bounds) < 2
        or not np.isfinite(trace).all()
        or not np.isfinite(commands).all()
        or dt <= 0
        or np.any(bounds <= 0)
        or not np.allclose(
            trace[1:, 0],
            trace[:-1, -1],
            atol=8 * np.finfo(np.float32).eps,
            rtol=128 * np.finfo(np.float32).eps,
        )
    ):
        raise ValueError("A finite continuous substep trace is required")
    outside = (trace > objective.tolerance + 1e-12).astype(float)
    horizon = len(trace) * (trace.shape[1] - 1) * dt
    outside_time = dt * ((outside[:, :-1] + outside[:, 1:]) / 2).sum()
    squared = (commands / bounds) ** 2
    effort = objective.effort_weight * np.mean(
        squared[:, 0] + squared[:, 1:].mean(axis=1)
    )
    inside = (
        np.r_[trace[0, 0], trace[:, 1:].ravel()] <= objective.tolerance + 1e-12
    )
    changes = np.diff(np.r_[False, inside, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    eligible = (ends - starts) * dt >= objective.hold - 1e-12
    settled = bool(len(ends) and ends[-1] == len(inside) - 1 and eligible[-1])
    return {
        "cost": float(outside_time / horizon + effort),
        "usable": float(1 - outside_time / horizon),
        "effort": float(effort),
        "settled": settled,
        "settling_s": float(starts[-1] * dt) if settled else None,
        "first_ready_s": (
            float(starts[eligible][0] * dt + objective.hold)
            if eligible.any()
            else None
        ),
        "horizon_s": horizon,
    }


def summarize(
    records: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Compare matched episode lists against the fixed reference.

    Args:
        records: Per-method metrics in the same episode order.

    Returns:
        Mean signed cost and usable-time deltas in percentage points.

    Raises:
        ValueError: If methods have missing or mismatched episodes.
    """
    reference = records["reference"]
    if not reference or any(
        len(rows) != len(reference) for rows in records.values()
    ):
        raise ValueError(
            "All methods need the same nonempty paired episode set"
        )
    output = {}
    for method, rows in records.items():
        cost = 100 * np.array(
            [
                r["cost"] - b["cost"]
                for r, b in zip(rows, reference, strict=True)
            ]
        )
        usable = 100 * np.array(
            [
                r["usable"] - b["usable"]
                for r, b in zip(rows, reference, strict=True)
            ]
        )
        output[method] = {
            "cost_delta_pp": float(cost.mean()),
            "usable_delta_pp": float(usable.mean()),
            "paired_cost_delta_pp": cost.tolist(),
            "paired_usable_delta_pp": usable.tolist(),
            "settled": sum(r["settled"] for r in rows),
            "episodes": len(rows),
            "lower_cost_episodes": int(np.sum(cost < 0)),
        }
    return output

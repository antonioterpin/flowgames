"""Export two-output search results as tables and plots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import TypedDict

import goggles as gg
import numpy as np

from experiments.open_loop_optimization.shared.solvers.base import Trial
from flowgames.geometry.boundary import find_boundary


class _GrowthRow(TypedDict):
    """Boundary statistics for the first ``n`` valid trials."""

    n: int
    boundary_points: int
    boundary_area: float
    alpha: float
    trusted: bool


def log_boundary_report(
    *,
    trials: Sequence[Trial],
    outputs: Sequence[str],
    logger: gg.GogglesLogger | None = None,
) -> None:
    """Log boundary vertices and area estimates for a search.

    Include only trials with finite values for both outputs.

    Goggles records ordered boundary trials, boundary growth statistics,
    for every prefix of valid measurements. The experiment's
    handlers control storage and delivery.

    Args:
        trials: The search's trials, in the order measured.
        outputs: The two outputs, as named in each trial's scores.
        logger: Goggles destination for metrics, tables and figures.
            Handlers remain owned by the caller.

    Raises:
        ValueError: If outputs are not two distinct names, or the valid
            measurements cannot form a two-dimensional boundary.
    """
    if len(outputs) != 2 or len(set(outputs)) != 2:
        raise ValueError("The plotted report requires two distinct outputs.")
    logger = (
        logger
        if logger is not None
        else gg.get_logger(
            __name__,
            scope="flowgames.experiments.open_loop_optimization",
            with_metrics=True,
        )
    )
    kept = [t for t in trials if _has_outputs(t, outputs)]
    points = np.array([[t.scores[o] for o in outputs] for t in kept])
    boundary = find_boundary(points)
    growth = [_growth_row(points[:n], n) for n in range(3, len(points) + 1)]

    logger.artifact(
        [asdict(kept[i]) for i in boundary.indices],
        step=len(kept),
        name="boundary",
        format="json",
    )
    logger.artifact(
        growth, step=len(kept), name="boundary_growth", format="json"
    )
    logger.dictionary("boundary", dict(growth[-1]), step=len(kept))


def _has_outputs(trial: Trial, outputs: Sequence[str]) -> bool:
    """Check that a trial has finite values for both outputs."""
    values = [trial.scores.get(o) for o in outputs]
    return all(isinstance(v, int | float) and np.isfinite(v) for v in values)


def _growth_row(points: np.ndarray, n: int) -> _GrowthRow:
    """Compute boundary statistics for the first ``n`` outcomes.

    Args:
        points: The first ``n`` outcomes.
        n: Their count.

    Returns:
        Boundary statistics, with zero vertices and area for collinear data.
    """
    try:
        boundary = find_boundary(points)
    except ValueError:
        return {
            "n": n,
            "boundary_points": 0,
            "boundary_area": 0.0,
            "alpha": np.nan,
            "trusted": False,
        }
    return {
        "n": n,
        "boundary_points": len(boundary.indices),
        "boundary_area": boundary.volume,
        "alpha": boundary.alpha,
        "trusted": boundary.trusted,
    }

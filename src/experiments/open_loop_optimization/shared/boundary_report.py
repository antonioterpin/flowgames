"""Record boundary trials and scalar growth metrics for a search."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

import goggles as gg
import numpy as np

from experiments.open_loop_optimization.shared.solvers.base import Trial
from flowgames.geometry.boundary import find_boundary


def log_boundary_report(
    *,
    trials: Sequence[Trial],
    outputs: Sequence[str],
    logger: gg.GogglesLogger | None = None,
) -> None:
    """Log boundary vertices and area estimates for a search.

    Include only trials with finite values for both outputs.

    Args:
        trials: The search's trials, in the order measured.
        outputs: The two outputs, as named in each trial's scores.
        logger: Destination for metrics and tables.
            Handlers remain owned by the caller.

    Raises:
        ValueError: If outputs are not two distinct names, or the valid
            measurements cannot form a two-dimensional boundary.
    """
    if len(outputs) != 2 or len(set(outputs)) != 2:
        raise ValueError("The boundary report requires two distinct outputs.")
    logger = (
        logger
        if logger is not None
        else gg.get_logger(
            __name__,
            scope="flowgames.experiments.open_loop_optimization.boundary",
            with_metrics=True,
        )
    )
    kept = [t for t in trials if _has_outputs(t, outputs)]
    points = np.array([[t.scores[o] for o in outputs] for t in kept])
    boundary = find_boundary(points)

    for count in range(3, len(points) + 1):
        _log_growth(points[:count], logger)
    logger.artifact(
        [asdict(kept[i]) for i in boundary.indices],
        step=len(kept),
        name="boundary",
        format="json",
    )


def _has_outputs(trial: Trial, outputs: Sequence[str]) -> bool:
    """Check that a trial has finite values for both outputs."""
    values = [trial.scores.get(o) for o in outputs]
    return all(isinstance(v, int | float) and np.isfinite(v) for v in values)


def _log_growth(points: np.ndarray, logger: gg.GogglesLogger) -> None:
    """Log geometry at one trial count; collinear prefixes have zero area."""
    try:
        boundary = find_boundary(points)
    except ValueError:
        count, area, alpha, trusted = 0, 0.0, np.nan, False
    else:
        count, area, alpha, trusted = (
            len(boundary.indices),
            boundary.volume,
            boundary.alpha,
            boundary.trusted,
        )
    step = len(points)
    logger.scalar("boundary/points", count, step=step)
    logger.scalar("boundary/area", area, step=step)
    logger.scalar("boundary/alpha", alpha, step=step)
    logger.scalar("boundary/trusted", int(trusted), step=step)

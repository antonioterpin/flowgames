"""Scalar progress and a final summary of lift-to-drag searches."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import goggles as gg
import numpy as np

from experiments.open_loop_optimization.foil_v1 import config as foil_config
from experiments.open_loop_optimization.shared.solvers.base import Trial

__all__ = ["OBJECTIVE", "describe", "log_report"]

# The search's objective, as foil_config.OBJECTIVES names it.
OBJECTIVE = "lift_to_drag"
logger = gg.get_logger(
    __name__,
    scope="flowgames.experiments.open_loop_optimization.ldmax",
    with_metrics=True,
)


def log_report(trials: Sequence[Trial]) -> None:
    """Log measured forces and running objective values at each trial step."""
    best = np.nan
    for step, (trial, ratio) in enumerate(
        zip(trials, _ratios(trials), strict=True), 1
    ):
        if np.isfinite(ratio) and (np.isnan(best) or ratio > best):
            best = float(ratio)
        for name, value in trial.scores.items():
            if name != "lift_to_drag":
                logger.scalar(f"objective/{name}", value, step=step)
        logger.scalar("objective/lift_to_drag", float(ratio), step=step)
        logger.scalar("objective/best_lift_to_drag", best, step=step)
        leader = trial.extra.get("best_by_mean") or {}
        logger.scalar(
            "objective/best_by_mean", leader.get("objective", np.nan), step=step
        )


def describe(trials: Sequence[Trial], out_dir: Path) -> str:
    """Summarize the best finite measured objective."""
    ratios = _ratios(trials)
    valid = np.flatnonzero(np.isfinite(ratios))
    best = int(valid[np.argmax(ratios[valid])]) if len(valid) else None
    return (
        f"[ldmax] {len(trials)} poses"
        + (
            f": best L/D {ratios[best]:.2f} at pose {best + 1}"
            if best is not None
            else ""
        )
        + f"; files in {out_dir}"
    )


def _ratios(trials: Sequence[Trial]) -> np.ndarray:
    """Each trial's lift over drag; NaN where it was not measured."""
    outcomes = np.array(
        [
            [t.scores.get(o, np.nan) for o in foil_config.OUTPUTS]
            for t in trials
        ],
        dtype=float,
    ).reshape(-1, 2)
    return foil_config.lift_to_drag(outcomes)

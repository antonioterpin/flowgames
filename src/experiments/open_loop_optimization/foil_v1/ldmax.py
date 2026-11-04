"""Report lift-to-drag objective searches from their recorded trials.

Write progress tables from measured force observations.
"""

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
    scope="flowgames.experiments.open_loop_optimization",
    with_metrics=True,
)


def log_report(trials: Sequence[Trial]) -> list[dict[str, float | int | str]]:
    """Log measured objective progress through the run's Goggles handlers."""
    rows = _progress(trials)
    logger.artifact(
        rows, step=len(trials), name="objective_progress", format="json"
    )
    if rows:
        logger.dictionary(
            "objective",
            {
                key: value
                for key, value in rows[-1].items()
                if key != "trial_id"
            },
            step=len(trials),
        )
    return rows


def describe(
    rows: Sequence[dict[str, float | int | str]], out_dir: Path
) -> str:
    """One line on the search: its best and where its files are.

    Args:
        rows: The progress table's rows.
        out_dir: The search's folder.

    Returns:
        The line.
    """
    best = max(
        (r for r in rows if np.isfinite(float(r["lift_to_drag"]))),
        key=lambda r: float(r["lift_to_drag"]),
        default=None,
    )
    return (
        f"[ldmax] {len(rows)} poses"
        + (
            f": best L/D {float(best['lift_to_drag']):.2f} at pose "
            f"{best['pose']}"
            if best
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


def _progress(trials: Sequence[Trial]) -> list[dict[str, float | int | str]]:
    """One row per pose: its forces, L/D and the bests so far."""
    rows: list[dict[str, float | int | str]] = []
    best = -np.inf
    for number, (trial, ratio) in enumerate(
        zip(trials, _ratios(trials), strict=True), start=1
    ):
        if np.isfinite(ratio):
            best = max(best, float(ratio))
        leader = trial.extra.get("best_by_mean") or {}
        rows.append(
            {
                "pose": number,
                "trial_id": trial.trial_id,
                "lift_mn": float(trial.scores.get("lift_mn", np.nan)),
                "drag_mn": float(trial.scores.get("drag_mn", np.nan)),
                "lift_to_drag": float(ratio),
                "best_lift_to_drag": best,
                "best_by_mean": float(leader.get("objective", np.nan)),
            }
        )
    return rows

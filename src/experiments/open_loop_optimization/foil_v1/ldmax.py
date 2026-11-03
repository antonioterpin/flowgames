"""Report lift-to-drag objective searches from their recorded trials.

Write progress tables from measured force observations.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from experiments.open_loop_optimization.foil_v1 import campaign
from experiments.open_loop_optimization.shared.solvers.base import Trial

__all__ = ["OBJECTIVE", "describe", "write_report"]

# The search's objective, as campaign.OBJECTIVES names it.
OBJECTIVE = "lift_to_drag"
_PROGRESS_FIELDS: tuple[str, ...] = (
    "pose",
    "trial_id",
    "lift_mn",
    "drag_mn",
    "lift_to_drag",
    "best_lift_to_drag",
    "best_by_mean",
)


def write_report(
    out_dir: Path, trials: Sequence[Trial]
) -> list[dict[str, float | int | str]]:
    """Write the search's progress table.

    Args:
        out_dir: The search's folder.
        trials: The search's trials, in order.

    Returns:
        The progress table's rows, one per pose.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _progress(trials)
    _write_progress(out_dir / "progress.csv", rows)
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
        [[t.scores.get(o, np.nan) for o in campaign.OUTPUTS] for t in trials],
        dtype=float,
    ).reshape(-1, 2)
    return campaign.lift_to_drag(outcomes)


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


def _write_progress(
    path: Path, rows: Sequence[dict[str, float | int | str]]
) -> None:
    """Writes the progress table."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_PROGRESS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

"""Progress reports for the BEACON force-fluctuation objective.

Tables include measured spreads, joint tracking errors, model
inclusion and the model's current best posterior mean.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path

from experiments.open_loop_optimization.foil_v1 import campaign
from experiments.open_loop_optimization.shared.solvers.base import (
    TeamScores,
    Trial,
)

__all__ = ["OBJECTIVE", "describe", "progress_line", "write_report"]

# The search's objective, as campaign.OBJECTIVES names it.
OBJECTIVE = "lift_spread"
_PROGRESS_FIELDS: tuple[str, ...] = (
    "episode",
    "trial_id",
    "lift_spread_mn",
    "drag_spread_mn",
    "lift_mn",
    "drag_mn",
    "lift_to_drag",
    "joint_error_deg",
    "modelled",
    "largest_lift_spread_mn",
    "best_by_mean_mn",
)

Row = dict[str, float | int | str]


def write_report(out_dir: Path, trials: Sequence[Trial]) -> list[Row]:
    """Write the search's progress table.

    Args:
        out_dir: The search's folder.
        trials: The search's trials, in order.

    Returns:
        The progress table's rows, one per episode.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _progress(trials)
    _write_progress(out_dir / "progress.csv", rows)
    return rows


def describe(rows: Sequence[Row], out_dir: Path) -> str:
    """One line on the search: its largest spread and where its files are.

    Args:
        rows: The progress table's rows.
        out_dir: The search's folder.

    Returns:
        The line.
    """
    modelled = [r for r in rows if int(r["modelled"])]
    largest = max(
        modelled, key=lambda r: float(r["lift_spread_mn"]), default=None
    )
    by_mean = float(rows[-1]["best_by_mean_mn"]) if rows else math.nan
    return (
        f"[unsteady] {len(rows)} episodes, {len(rows) - len(modelled)} left "
        "out"
        + (
            f": largest lift spread {float(largest['lift_spread_mn']):.2f} mN "
            f"at episode {largest['episode']}"
            if largest
            else ""
        )
        + (
            f"; the model's best by its mean {by_mean:.2f} mN"
            if math.isfinite(by_mean)
            else ""
        )
        + f"; files in {out_dir}"
    )


def progress_line(scores: TeamScores) -> str:
    """An episode's lift spread for its progress line, and why it was out.

    Args:
        scores: The episode's scores.

    Returns:
        Its lift spread, mN, and, if it was left out of the model, the
        joint error that left it out.
    """
    line = f"lift spread {float(scores['lift_spread_mn']):.2f} mN"
    if not _modelled(scores):
        line += (
            ", excluded from model "
            f"(joint error {float(scores['joint_error_deg']):.2f} deg; "
            "check force and tracking measurements)"
        )
    return line


def _modelled(scores: TeamScores) -> bool:
    """Whether BEACON modelled the episode: both its outputs finite."""
    return all(
        math.isfinite(float(scores.get(o, math.nan)))
        for o in campaign.SPREAD_OUTPUTS
    )


def _progress(trials: Sequence[Trial]) -> list[Row]:
    """One row per episode: its scores, whether modelled, the bests."""
    rows: list[Row] = []
    largest = math.nan
    for number, trial in enumerate(trials, start=1):
        scores = trial.scores
        modelled = _modelled(scores)
        spread = float(scores.get("lift_spread_mn", math.nan))
        if modelled and (math.isnan(largest) or spread > largest):
            largest = spread
        leader = trial.extra.get("best_by_mean") or {}
        rows.append(
            {
                "episode": number,
                "trial_id": trial.trial_id,
                "lift_spread_mn": spread,
                "drag_spread_mn": float(scores.get("drag_spread_mn", math.nan)),
                "lift_mn": float(scores.get("lift_mn", math.nan)),
                "drag_mn": float(scores.get("drag_mn", math.nan)),
                "lift_to_drag": float(scores.get("lift_to_drag", math.nan)),
                "joint_error_deg": float(
                    scores.get("joint_error_deg", math.nan)
                ),
                "modelled": int(modelled),
                "largest_lift_spread_mn": largest,
                # The model's best log spread, back in mN.
                "best_by_mean_mn": math.exp(
                    float(leader.get("objective", math.nan))
                ),
            }
        )
    return rows


def _write_progress(path: Path, rows: Sequence[Row]) -> None:
    """Writes the progress table."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_PROGRESS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

"""Report lift-to-drag objective searches from their recorded trials.

Write progress tables and figures from measured force observations.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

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
    """Writes the search's progress table and its two figures.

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
    _progress_figure(rows).savefig(out_dir / "ldmax_progress.png", dpi=120)
    _forces_figure(trials).savefig(out_dir / "ldmax_forces.png", dpi=120)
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


def _progress_figure(rows: Sequence[dict[str, float | int | str]]) -> Figure:
    """Lift over drag against pose: each, the best so far, by the mean."""
    figure = Figure(figsize=(7, 4.2))
    axes = figure.subplots()
    poses = [int(r["pose"]) for r in rows]
    axes.plot(
        poses,
        [float(r["lift_to_drag"]) for r in rows],
        ".",
        color="0.6",
        label="each pose",
    )
    axes.step(
        poses,
        [float(r["best_lift_to_drag"]) for r in rows],
        where="post",
        color="C0",
        label="best measured so far",
    )
    axes.plot(
        poses,
        [float(r["best_by_mean"]) for r in rows],
        "--",
        color="C2",
        label="best by the model's mean",
    )
    axes.set_xlabel("pose")
    axes.set_ylabel("lift over drag")
    axes.set_title("L/D search")
    axes.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    return figure


def _forces_figure(trials: Sequence[Trial]) -> Figure:
    """Drag across, lift up: every pose, early to late, and the best."""
    figure = Figure(figsize=(7, 6))
    axes = figure.subplots()
    measured = np.array(
        [[t.scores.get(o, np.nan) for o in campaign.OUTPUTS] for t in trials],
        dtype=float,
    ).reshape(-1, 2)
    measured = measured[np.isfinite(measured).all(axis=1)]
    if len(measured):
        axes.scatter(
            measured[:, 1],
            measured[:, 0],
            c=np.arange(len(measured)),
            cmap="viridis",
            s=16,
            zorder=3,
            label="every pose, early to late",
        )
        ratios = campaign.lift_to_drag(measured)
        lift, drag = measured[int(np.argmax(ratios))]
        reach = max(axes.get_xlim()[1], drag)
        axes.plot(
            [0.0, reach],
            [0.0, reach * float(ratios.max())],
            "--",
            color="crimson",
            linewidth=1,
        )
        axes.plot(
            [drag],
            [lift],
            marker="*",
            markersize=14,
            linestyle="none",
            color="crimson",
            label=f"best L/D {float(ratios.max()):.2f}",
        )
    axes.set_xlabel("drag (mN)")
    axes.set_ylabel("lift (mN)")
    if len(measured):
        axes.legend(fontsize=8)
    figure.tight_layout()
    return figure

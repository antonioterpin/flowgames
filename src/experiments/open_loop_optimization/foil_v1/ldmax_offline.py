r"""Search the foil's best lift over drag offline, from a BEACON run.

The search starts from a BEACON run's measurements and spends its budget
on lift over drag: BEACON's model and Thompson draw, with lift over drag
(drag floored at 1 mN, as the reward floors it) as the objective instead
of novelty, and the grid neighbours of the best poses so far among the
candidates (see ``shared/solvers/beacon.py``). It searches ``--joint-range``
(±5 deg by default, up to 10), only the poses inside the wall that
NeuralFoil is sure of (``--confidence-floor``, 0.9 by default). Every
pose is scored with the ``foil_force`` law at the given water speed
(NeuralFoil, the ``sim-foil`` extra).

Its files go in the BEACON run's ``ldmax/<timestamp>/`` folder, unless
``--out`` names another:

- ``trials.jsonl``: the new poses only, in BEACON's format;
- ``progress.csv``: per new pose, its forces, its lift over drag, the best
  measured so far (the BEACON run's poses counted) and the best by the
  model's mean;
- ``ldmax_progress.png``: lift over drag against pose;
- ``ldmax_boundary.png``: drag across and lift up, the BEACON run's
  boundary as an outline, the search's poses, and the line from the
  origin through the best.

Usage:

.. code-block:: console

    $ uv run --extra sim-foil python -m \
        experiments.open_loop_optimization.foil_v1.ldmax_offline \
        --start <BEACON run> [--budget 50] [--seed 0] [--joint-range 5] \
        [--confidence-floor 0.9] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from experiments.foil_control.setup_v1 import optimum
from experiments.open_loop_optimization.foil_v1 import campaign
from experiments.open_loop_optimization.shared.boundary import find_boundary
from experiments.open_loop_optimization.shared.solvers.base import Trial
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
)
from flowgames.actuation.hw.kstx06plus.config import JOINT_ANGLE_DEFAULT_DEG

# The search's folder, inside the BEACON run's.
LDMAX_DIR = "ldmax"
OBJECTIVE = "lift_to_drag"
# Command-line flags that override a BEACON setting of the same name.
_SETTINGS = ("candidate_pool_size", "gp_n_iter")
_PROGRESS_FIELDS: tuple[str, ...] = (
    "pose",
    "trial_id",
    "lift_mn",
    "drag_mn",
    "lift_to_drag",
    "best_lift_to_drag",
    "best_by_mean",
)


def _ratios(trials: Sequence[Trial]) -> np.ndarray:
    """Each trial's lift over drag; NaN where it was not measured."""
    outcomes = np.array(
        [[t.scores.get(o, np.nan) for o in campaign.OUTPUTS] for t in trials],
        dtype=float,
    ).reshape(-1, 2)
    return campaign.lift_to_drag(outcomes)


def main(argv: Sequence[str] | None = None) -> None:
    """Runs one offline L/D search from a BEACON run and reports it.

    Args:
        argv: Command-line arguments; ``sys.argv`` when ``None``.

    Raises:
        ValueError: If ``--start`` holds no ``trials.jsonl``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "The foil's best lift over drag, offline: BEACON with lift over "
            "drag as its objective, from a BEACON run's measurements."
        )
    )
    parser.add_argument(
        "--start",
        type=Path,
        required=True,
        help="The BEACON run's output folder, holding trials.jsonl.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=50,
        help="New poses to measure (default: %(default)s).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed (default: %(default)s)."
    )
    for setting in _SETTINGS:
        parser.add_argument(
            f"--{setting.replace('_', '-')}",
            type=int,
            default=None,
            help=f"BEACON's {setting} (default: the campaign's).",
        )
    parser.add_argument(
        "--water-speed",
        type=float,
        default=optimum.WATER_SPEED_M_S,
        help="The water speed, m/s (default: %(default)s, at 300 RPM).",
    )
    parser.add_argument(
        "--wall-limit",
        type=float,
        default=campaign.WALL_LIMIT_MM,
        help="How far link 7's tip may reach, mm (default: %(default)s).",
    )
    parser.add_argument(
        "--joint-range",
        type=float,
        default=JOINT_ANGLE_DEFAULT_DEG,
        help=(
            "How far each joint may turn either way, deg (default: "
            "%(default)s; at most 10)."
        ),
    )
    parser.add_argument(
        "--confidence-floor",
        type=float,
        default=optimum.CONFIDENCE_FLOOR,
        help=(
            "The least confidence of NeuralFoil's a pose may have "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder (default: <start>/ldmax/<timestamp>).",
    )
    args = parser.parse_args(argv)

    start = campaign.read_trials(args.start)
    out = args.out or args.start / LDMAX_DIR / time.strftime(
        "%Y-%m-%d_%H-%M-%S"
    )
    overrides = {
        s: getattr(args, s) for s in _SETTINGS if getattr(args, s) is not None
    }
    # The start replaces BEACON's own; init_size is unused, 2 keeps the
    # settings valid for any budget.
    config = campaign.beacon_config(
        out,
        joint_range_deg=args.joint_range,
        budget=args.budget,
        seed=args.seed,
        init_size=2,
        **overrides,
    )
    solver = BeaconSolver(
        config,
        admissible=campaign.all_of(
            campaign.trailing_edge_clear(args.wall_limit),
            campaign.confident(
                args.confidence_floor, water_speed_m_s=args.water_speed
            ),
        ),
        objective=campaign.lift_to_drag,
        objective_name=OBJECTIVE,
        start=start,
    )
    evaluator = campaign.reporting(
        campaign.offline_evaluator(args.water_speed), config.budget
    )
    trials = solver.run(evaluator).trials

    start_best = float(np.nanmax(_ratios(start), initial=-np.inf))
    rows = _progress(trials, start_best)
    _write_progress(out / "progress.csv", rows)
    _progress_figure(rows, start_best).savefig(
        out / "ldmax_progress.png", dpi=120
    )
    _boundary_figure(start, trials).savefig(out / "ldmax_boundary.png", dpi=120)
    best = max(rows, key=lambda r: r["lift_to_drag"], default=None)
    found = rows[-1]["best_lift_to_drag"] if rows else start_best
    print(
        f"[ldmax] {len(trials)} poses from {len(start)}: best L/D "
        f"{found:.2f} (the start's {start_best:.2f})"
        + (
            f", the search's best {best['lift_to_drag']:.2f} at pose "
            f"{best['pose']}"
            if best
            else ""
        )
        + f"; files in {out}"
    )


def _progress(
    trials: Sequence[Trial], start_best: float
) -> list[dict[str, float | int | str]]:
    """One row per new pose: its forces, L/D and the bests so far."""
    rows: list[dict[str, float | int | str]] = []
    best = start_best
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


def _progress_figure(
    rows: Sequence[dict[str, float | int | str]], start_best: float
) -> Figure:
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
    axes.axhline(
        start_best, color="0.4", linestyle=":", label="the BEACON run's best"
    )
    axes.set_xlabel("pose of the search")
    axes.set_ylabel("lift over drag")
    axes.set_title("L/D search from a BEACON run")
    axes.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    return figure


def _boundary_figure(start: Sequence[Trial], trials: Sequence[Trial]) -> Figure:
    """Drag across, lift up: the start's boundary, the search, the best."""
    figure = Figure(figsize=(7, 6))
    axes = figure.subplots()
    measured = [
        t
        for t in [*start, *trials]
        if np.isfinite(
            [t.scores.get(o, np.nan) for o in campaign.OUTPUTS]
        ).all()
    ]
    first = np.array(
        [
            [t.scores[o] for o in campaign.OUTPUTS]
            for t in start
            if t in measured
        ]
    ).reshape(-1, 2)
    try:
        loop = first[find_boundary(first).indices]
        loop = np.vstack([loop, loop[:1]])
        axes.plot(
            loop[:, 1], loop[:, 0], "-", color="0.45", label="BEACON's boundary"
        )
    except ValueError:
        pass
    found = np.array(
        [
            [t.scores[o] for o in campaign.OUTPUTS]
            for t in trials
            if t in measured
        ]
    ).reshape(-1, 2)
    if len(found):
        axes.scatter(
            found[:, 1],
            found[:, 0],
            c=np.arange(len(found)),
            cmap="viridis",
            s=16,
            zorder=3,
            label="the search's poses, early to late",
        )
    if measured:
        ratios = _ratios(measured)
        best = measured[int(np.nanargmax(ratios))]
        lift, drag = (best.scores[o] for o in campaign.OUTPUTS)
        reach = max(axes.get_xlim()[1], drag)
        axes.plot(
            [0.0, reach],
            [0.0, reach * float(np.nanmax(ratios))],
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
            label=f"best L/D {float(np.nanmax(ratios)):.2f}",
        )
    axes.set_xlabel("drag (mN)")
    axes.set_ylabel("lift (mN)")
    axes.legend(fontsize=8)
    figure.tight_layout()
    return figure


if __name__ == "__main__":
    main()

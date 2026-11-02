r"""Search the simulated foil's lift-to-drag objective.

Use the shared BEACON solver with actuator bounds, tip clearance and a
NeuralFoil confidence threshold. Save trials, objective progress and figures
under ``RESULTS_DIR`` or the directory supplied with ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from experiments.foil_control.setup_v1 import optimum
from experiments.open_loop_optimization.foil_v1 import campaign
from experiments.open_loop_optimization.shared.solvers.base import Trial
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
)
from experiments.shared.composition import load_shared_config
from flowgames.actuation.shared.kstx06plus import tip_within_limit

# Where a search's folder goes, without --out.
RESULTS_DIR = Path("results/experiments/open_loop_optimization/foil_ldmax")
OBJECTIVE = "lift_to_drag"
# Command-line flags that override a BEACON setting of the same name.
_SETTINGS = ("init_size", "candidate_pool_size", "gp_n_iter")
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
    """Runs one offline L/D search and reports it.

    Args:
        argv: Command-line arguments; ``sys.argv`` when ``None``.
    """
    defaults = load_shared_config("beacon")
    foil_defaults = campaign.load_foil_config()
    parser = argparse.ArgumentParser(
        description=(
            "The foil's best lift over drag, offline: random poses, then "
            "BEACON with lift over drag as its objective."
        )
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=defaults["budget"],
        help="Poses to measure, the random ones included (default: "
        "%(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults["seed"],
        help="Seed (default: %(default)s).",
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
        default=foil_defaults.wall_limit_mm,
        help="How far link 7's tip may reach, mm (default: %(default)s).",
    )
    parser.add_argument(
        "--joint-range",
        type=float,
        default=None,
        help=(
            "How far each joint may turn either way, deg (default: "
            "the resolved actuator limits)."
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
        help="Output folder (default: RESULTS_DIR/<timestamp>).",
    )
    args = parser.parse_args(argv)

    out = args.out or RESULTS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S")
    overrides = {
        s: getattr(args, s) for s in _SETTINGS if getattr(args, s) is not None
    }
    foil = campaign.load_foil_config(
        **(
            {"max_angle_deg": args.joint_range}
            if args.joint_range is not None
            else {}
        ),
        wall_limit_mm=args.wall_limit,
    )
    config = campaign.beacon_config(
        out,
        foil=foil,
        budget=args.budget,
        seed=args.seed,
        **overrides,
    )
    solver = BeaconSolver(
        config,
        admissible=campaign.all_of(
            partial(tip_within_limit, wall_limit_mm=foil.wall_limit_mm),
            campaign.confident(
                args.confidence_floor, water_speed_m_s=args.water_speed
            ),
        ),
        objective=campaign.lift_to_drag,
        objective_name=OBJECTIVE,
    )
    evaluator = campaign.reporting(
        campaign.offline_evaluator(args.water_speed), config.budget
    )
    trials = solver.run(evaluator).trials

    rows = _progress(trials)
    _write_progress(out / "progress.csv", rows)
    _progress_figure(rows).savefig(out / "ldmax_progress.png", dpi=120)
    _forces_figure(trials).savefig(out / "ldmax_forces.png", dpi=120)
    best = max(rows, key=lambda r: float(r["lift_to_drag"]), default=None)
    print(
        f"[ldmax] {len(trials)} poses"
        + (
            f": best L/D {float(best['lift_to_drag']):.2f} at pose "
            f"{best['pose']}"
            if best
            else ""
        )
        + f"; files in {out}"
    )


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
    axes.legend(fontsize=8)
    figure.tight_layout()
    return figure


if __name__ == "__main__":
    main()

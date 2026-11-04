"""Scalar progress and a final summary of force-fluctuation searches."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import goggles as gg
import numpy as np

from experiments.open_loop_optimization.foil_v1 import config as foil_config
from experiments.open_loop_optimization.shared.solvers.base import (
    TeamScores,
    Trial,
)

OBJECTIVE = "lift_spread"
logger = gg.get_logger(
    __name__,
    scope="flowgames.experiments.open_loop_optimization.unsteady",
    with_metrics=True,
)


def log_report(trials: Sequence[Trial]) -> None:
    """Log measured scores and running best values at each trial step."""
    largest = np.nan
    for step, trial in enumerate(trials, start=1):
        modelled = _modelled(trial.scores)
        spread = float(trial.scores.get("lift_spread_mn", np.nan))
        if modelled and (np.isnan(largest) or spread > largest):
            largest = spread
        for name, value in trial.scores.items():
            logger.scalar(f"spread/{name}", value, step=step)
        logger.scalar("spread/modelled", int(modelled), step=step)
        logger.scalar("spread/largest_lift_spread_mn", largest, step=step)
        logger.scalar("spread/best_by_mean_mn", _best_by_mean(trial), step=step)


def describe(trials: Sequence[Trial], out_dir: Path) -> str:
    """Summarize the best eligible measurement and posterior estimate."""
    modelled = [(i, t) for i, t in enumerate(trials, 1) if _modelled(t.scores)]
    largest = max(
        modelled,
        key=lambda item: item[1].scores["lift_spread_mn"],
        default=None,
    )
    by_mean = _best_by_mean(trials[-1]) if trials else np.nan
    return (
        f"[unsteady] {len(trials)} episodes, "
        f"{len(trials) - len(modelled)} left out"
        + (
            ": largest lift spread "
            f"{largest[1].scores['lift_spread_mn']:.2f} mN "
            f"at episode {largest[0]}"
            if largest
            else ""
        )
        + (
            f"; the model's best by its mean {by_mean:.2f} mN"
            if np.isfinite(by_mean)
            else ""
        )
        + f"; files in {out_dir}"
    )


def progress_line(scores: TeamScores) -> str:
    """Describe one episode's spread and any tracking rejection."""
    line = f"lift spread {float(scores['lift_spread_mn']):.2f} mN"
    if not _modelled(scores):
        line += (
            ", excluded from model "
            f"(joint error {float(scores['joint_error_deg']):.2f} deg; "
            "check force and tracking measurements)"
        )
    return line


def _modelled(scores: TeamScores) -> bool:
    """Whether both objective outputs can enter model fitting."""
    return all(
        np.isfinite(scores.get(key, np.nan))
        for key in foil_config.SPREAD_OUTPUTS
    )


def _best_by_mean(trial: Trial) -> float:
    """Convert the posterior's log-spread estimate to mN."""
    leader = trial.extra.get("best_by_mean") or {}
    return float(np.exp(leader.get("objective", np.nan)))

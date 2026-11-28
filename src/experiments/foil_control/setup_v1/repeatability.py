"""Select a measured foil pose for a replay experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.open_loop_optimization.foil_v1.config import (
    OBJECTIVES,
    OUTPUTS,
    read_trials,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial


def best_trial(beacon_run: Path, objective: str = "lift_to_drag") -> Trial:
    """Read the trial that scores best under a foil search objective.

    ``lift_to_drag`` ranks measured lift over drag with the reward's drag
    floor. ``mean_reward``, set by any ``objective=`` preset, ranks the
    source run's recorded mean episode reward: the lowest drag for
    ``drag_min``, the steadiest lift for ``lift_std_min`` or the lowest
    penalized drag for ``drag_min_lift_1pct``, when the source run was
    recorded with that preset's reward.

    Args:
        beacon_run: Run folder containing recorded trial artifacts.
        objective: Name of the objective in ``OBJECTIVES``.

    Returns:
        The recorded trial, with normalized action parameters and force scores.

    Raises:
        ValueError: If the objective is unknown, the run has no recorded
            trials or no trial has finite scores for the objective.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown foil objective: {objective!r}")
    outputs = ("mean_reward",) if objective == "mean_reward" else OUTPUTS
    trials = read_trials(beacon_run)
    if not trials:
        raise ValueError(f"{beacon_run} has no recorded trials")
    best: Trial | None = None
    best_score = -np.inf
    for trial in trials:
        scores = trial.scores or {}
        values = [scores.get(name) for name in outputs]
        if not all(
            isinstance(value, (int, float)) and np.isfinite(value)
            for value in values
        ):
            continue
        score = float(OBJECTIVES[objective](np.asarray(values, dtype=float))[0])
        if score > best_score:
            best = trial
            best_score = score
    if best is None:
        raise ValueError(
            f"No trial in {beacon_run} has finite {' and '.join(outputs)}"
        )
    return best

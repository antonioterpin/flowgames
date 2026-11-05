"""Select a measured foil pose for a replay experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.foil_control.setup_v1.metrics import lift_to_drag
from experiments.open_loop_optimization.shared.solvers._io import read_trials
from experiments.open_loop_optimization.shared.solvers.base import Trial


def ldmax_trial(beacon_run: Path) -> Trial:
    """Read the trial with the highest measured lift-to-drag ratio.

    Args:
        beacon_run: Run folder containing recorded trial artifacts.

    Returns:
        The recorded trial, with physical joint parameters and force scores.

    Raises:
        ValueError: If the run has no recorded trials or no finite force pair.
    """
    trials = read_trials(beacon_run)
    if not trials:
        raise ValueError(f"{beacon_run} has no recorded trials")
    best: Trial | None = None
    best_score = -np.inf
    for trial in trials:
        scores = trial.scores or {}
        lift, drag = scores.get("lift_mn"), scores.get("drag_mn")
        if not isinstance(lift, (int, float)) or not isinstance(
            drag, (int, float)
        ):
            continue
        if not (np.isfinite(lift) and np.isfinite(drag)):
            continue
        score = lift_to_drag(lift, drag)
        if score > best_score:
            best = trial
            best_score = score
    if best is None:
        raise ValueError(f"No trial in {beacon_run} has finite lift and drag")
    return best

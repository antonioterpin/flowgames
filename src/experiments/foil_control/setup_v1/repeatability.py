"""Select a measured foil pose for a replay experiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.foil_control.setup_v1.optimum import lift_to_drag
from experiments.open_loop_optimization.shared.solvers.base import Trial


def ldmax_trial(beacon_run: Path) -> Trial:
    """Read the trial with the highest measured lift-to-drag ratio.

    Args:
        beacon_run: Run folder containing ``trials.jsonl``.

    Returns:
        The recorded trial, with physical joint parameters and force scores.

    Raises:
        ValueError: If the run has no trials file or no finite force pair.
    """
    path = beacon_run / "trials.jsonl"
    if not path.is_file():
        raise ValueError(f"{beacon_run} has no trials.jsonl")
    best: Trial | None = None
    best_score = -np.inf
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        scores = record.get("scores") or {}
        lift, drag = scores.get("lift_mn"), scores.get("drag_mn")
        if not isinstance(lift, (int, float)) or not isinstance(
            drag, (int, float)
        ):
            continue
        if not (np.isfinite(lift) and np.isfinite(drag)):
            continue
        score = lift_to_drag(lift, drag)
        if score > best_score:
            best = Trial(
                trial_id=record["trial_id"],
                params=record["params"],
                scores=scores,
                extra=record.get("extra") or {},
            )
            best_score = score
    if best is None:
        raise ValueError(f"No trial in {path} has finite lift and drag")
    return best

"""Shared trial-record IO for the open_loop_optimization solvers.

Every solver writes the same ``{trial_id, params, scores, extra}`` JSONL
record per trial and (for the grid-style solvers) reduces the per-team
scores to a single best objective. These two helpers keep that shape in
one place so all four solvers stay byte-for-byte compatible.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.common.open_loop_optimization.solvers.base import Trial


def write_trials_jsonl(path: Path, trials: list[Trial]) -> None:
    """Write every trial to ``path`` as JSONL (full rewrite, resume-safe).

    Args:
        path: Destination file; truncated and rewritten in full on each
            call so an interrupted run can be resumed without leaving a
            half-written record.
        trials: Trials to serialize; each is written as one
            ``{trial_id, params, scores, extra}`` JSON object per line.
    """
    with path.open("w") as f:
        for trial in trials:
            _ = f.write(
                json.dumps(
                    obj={
                        "trial_id": trial.trial_id,
                        "params": trial.params,
                        "scores": trial.scores,
                        "extra": trial.extra,
                    }
                )
                + "\n"
            )
        f.flush()


def best_objective(
    trials: list[Trial], team: str, direction: str
) -> float | None:
    """Best ``team`` score over ``trials``, per ``direction``.

    Args:
        trials: Evaluated points to reduce; trials missing ``team`` in
            their scores are skipped.
        team: Score key to extract from each trial, selecting which
            team's objective to optimize.
        direction: ``"minimize"`` to return the smallest score, anything
            else (e.g. ``"maximize"``) to return the largest.

    Returns:
        The best ``team`` score across ``trials``, or ``None`` if no trial
        carries a score for ``team``.
    """
    values: list[float] = [t.scores[team] for t in trials if team in t.scores]
    if not values:
        return None
    return min(values) if direction == "minimize" else max(values)

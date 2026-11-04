"""Shared trial-record IO for the open_loop_optimization solvers.

Every solver writes the same ``{trial_id, params, scores, extra}`` JSONL
record per trial and (for the grid-style solvers) reduces the per-team
scores to a single best objective. These two helpers keep that shape in
one place so all solvers stay byte-for-byte compatible.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from experiments.open_loop_optimization.shared.solvers.base import Trial


def write_trials_jsonl(path: Path, trials: list[Trial]) -> None:
    """Write every trial to ``path`` as JSONL (full rewrite, resume-safe).

    Args:
        path: Destination file; replaced atomically after the complete
            checkpoint is written, so interrupted writes preserve the
            preceding trials.
        trials: Trials to serialize; each is written as one
            ``{trial_id, params, scores, extra}`` JSON object per line.
    """
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for trial in trials:
                stream.write(
                    json.dumps(
                        {
                            "trial_id": trial.trial_id,
                            "params": trial.params,
                            "scores": trial.scores,
                            "extra": trial.extra,
                        }
                    )
                    + "\n"
                )
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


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

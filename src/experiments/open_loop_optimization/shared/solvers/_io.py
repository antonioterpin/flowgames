"""Record measured trials and read them for reports and replay."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import goggles as gg

from experiments.open_loop_optimization.shared.solvers.base import Trial

logger = gg.get_logger(
    __name__,
    scope="flowgames.experiments.open_loop_optimization.trials",
    with_metrics=True,
)


def log_trials(
    trials: Sequence[Trial],
    *,
    destination: gg.GogglesLogger = logger,
    start_step: int = 1,
) -> None:
    """Record each completed measurement before starting the next evaluation."""
    for step, trial in enumerate(trials, start=start_step):
        record = asdict(trial)
        json.dumps(record)
        destination.artifact(
            record, step=step, name="trial", format="json", async_mode=False
        )


def read_trials(directory: Path) -> list[Trial]:
    """Read recorded trial artifacts, or a legacy trials.jsonl export."""
    records: dict[str, Trial] = {}
    events = directory / "log.jsonl"
    if events.is_file():
        with events.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                if (
                    event.get("kind") != "artifact"
                    or event.get("extra.name") != "trial"
                ):
                    continue
                record = json.loads((directory / event["payload"]).read_text())
                trial = Trial(**record)
                records[trial.trial_id] = trial
        if records:
            return list(records.values())
    legacy = directory / "trials.jsonl"
    if legacy.is_file():
        for line in legacy.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                record.setdefault("extra", {})
                try:
                    trial = Trial(**record)
                except TypeError as error:
                    raise ValueError(
                        f"Invalid trial record in {legacy}"
                    ) from error
                records[trial.trial_id] = trial
    return list(records.values())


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

"""Failed checkpoint writes preserve the last complete set of trials."""

import json
from pathlib import Path

import pytest

from experiments.open_loop_optimization.shared.solvers._io import (
    write_trials_jsonl,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial


def test_checkpoint_replacement_preserves_trial_metadata(
    tmp_path: Path,
) -> None:
    """A complete checkpoint contains every measured trial and solver field."""
    path = tmp_path / "trials.jsonl"
    trial = Trial(
        "first", {"angle": 1.0}, {"lift": 2.0}, {"status": "complete"}
    )
    write_trials_jsonl(path, [trial])
    write_trials_jsonl(path, [trial, Trial("second", {}, {"lift": 3.0}, {})])
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["trial_id"] for record in records] == [
        "first",
        "second",
    ], "Retain the full completed history"
    assert records[0]["extra"] == {
        "status": "complete"
    }, "Preserve solver metadata for warm starts"
    assert list(tmp_path.iterdir()) == [
        path
    ], "Remove temporary checkpoint files"


def test_failed_serialization_keeps_the_previous_checkpoint(
    tmp_path: Path,
) -> None:
    """A failed write cannot truncate previously completed evaluations."""
    path = tmp_path / "trials.jsonl"
    first = Trial("first", {}, {"lift": 2.0}, {})
    write_trials_jsonl(path, [first])
    previous = path.read_bytes()
    invalid = Trial("second", {}, {}, {"invalid": object()})
    with pytest.raises(TypeError, match="not JSON serializable"):
        write_trials_jsonl(path, [first, invalid])
    assert (
        path.read_bytes() == previous
    ), "Keep the last readable checkpoint after a write failure"
    assert list(tmp_path.iterdir()) == [
        path
    ], "Clean up the failed temporary write"

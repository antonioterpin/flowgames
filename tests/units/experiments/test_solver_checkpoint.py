"""Completed trial artifacts survive a later failed measurement record."""

import json
from pathlib import Path

import pytest

from experiments.foil_control.setup_v1.repeatability import ldmax_trial
from experiments.open_loop_optimization.shared.solvers._io import (
    log_trials,
    read_trials,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial

pytestmark = pytest.mark.usefixtures("trial_storage")


def test_trial_artifacts_preserve_measurements_and_metadata(
    tmp_path: Path,
) -> None:
    """Record each measurement independently and select its pose for replay."""
    first = Trial(
        "first",
        {f"action_{i}": 0.1 for i in range(1, 8)},
        {"lift_mn": 2.0, "drag_mn": 1.0},
        {"status": "complete"},
    )
    second = Trial(
        "second",
        {f"action_{i}": 0.2 for i in range(1, 8)},
        {"lift_mn": 3.0, "drag_mn": 1.0},
        {},
    )
    log_trials([first])
    previous = (tmp_path / "artifacts/trial_1.json").read_bytes()
    log_trials([second], start_step=2)
    assert read_trials(tmp_path) == [
        first,
        second,
    ], "Preserve the full measured history"
    assert (
        tmp_path / "artifacts/trial_1.json"
    ).read_bytes() == previous, (
        "Later trials cannot rewrite earlier measurements"
    )
    assert (
        ldmax_trial(tmp_path) == second
    ), "Replay selects the best recorded pose"
    assert not (
        tmp_path / "trials.jsonl"
    ).exists(), "Use the configured artifact storage"


def test_failed_serialization_preserves_completed_trials(
    tmp_path: Path,
) -> None:
    """Invalid metadata cannot damage earlier completed measurements."""
    first = Trial("first", {}, {"lift": 2.0}, {})
    log_trials([first])
    invalid = Trial("second", {}, {}, {"invalid": object()})
    with pytest.raises(TypeError, match="not JSON serializable"):
        log_trials([invalid], start_step=2)
    assert read_trials(tmp_path) == [
        first
    ], "Keep completed measurements after a later record fails"
    assert not (
        tmp_path / "artifacts/trial_2.json"
    ).exists(), "Do not create an incomplete artifact"


def test_unfinished_final_event_does_not_hide_completed_trials(
    tmp_path: Path,
) -> None:
    """Ignore a partial final event after a recording is interrupted."""
    first = Trial("first", {}, {"lift": 2.0}, {})
    log_trials([first])
    with (tmp_path / "log.jsonl").open("a") as stream:
        stream.write('{"kind": "artifact",')
    assert read_trials(tmp_path) == [
        first
    ], "Read the preceding complete events after interruption"


def test_legacy_trial_exports_remain_readable(tmp_path: Path) -> None:
    """Read existing JSONL exports that omit optional trial metadata."""
    record = {
        "trial_id": "legacy",
        "params": {"angle": 1.0},
        "scores": {"lift": 2.0},
    }
    (tmp_path / "trials.jsonl").write_text(json.dumps(record) + "\n")
    assert read_trials(tmp_path) == [
        Trial(**record, extra={})
    ], "Existing run exports remain readable"

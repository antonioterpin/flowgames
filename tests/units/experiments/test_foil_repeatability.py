"""Selecting a measured trial for repeatability replay."""

import json
from pathlib import Path

import pytest

from experiments.foil_control.setup_v1.repeatability import best_trial


def test_selects_measured_trial_with_reward_drag_floor(tmp_path: Path) -> None:
    """Keep the original trial, including its parameters and extra fields."""
    records = [
        {
            "trial_id": "unmeasured",
            "params": {f"action_{i}": 0.0 for i in range(1, 8)},
            "scores": {},
        },
        {
            "trial_id": "nonfinite",
            "params": {f"action_{i}": 0.0 for i in range(1, 8)},
            "scores": {"lift_mn": float("nan"), "drag_mn": 1.0},
        },
        {
            "trial_id": "small_drag",
            "params": {f"action_{i}": 0.0 for i in range(1, 8)},
            "scores": {"lift_mn": 3.0, "drag_mn": 0.2},
        },
        {
            "trial_id": "best",
            "params": {f"action_{i}": 0.2 for i in range(1, 8)},
            "scores": {"lift_mn": 60.0, "drag_mn": 12.0},
            "extra": {"acquisition": "novelty"},
        },
    ]
    (tmp_path / "trials.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records)
    )
    trial = best_trial(tmp_path)
    assert trial.trial_id == "best", "Use the same drag floor as the reward"
    assert trial.params == records[-1]["params"], "Retain the measured pose"
    assert trial.extra == records[-1]["extra"], "Keep acquisition metadata"


def test_selects_the_best_trial_under_the_named_objective(
    tmp_path: Path,
) -> None:
    """Rank by the recorded mean reward, such as minus drag, when named."""
    records = [
        {
            "trial_id": "high_ratio",
            "params": {f"action_{i}": 0.2 for i in range(1, 8)},
            "scores": {"lift_mn": 60.0, "drag_mn": 12.0, "mean_reward": -12.0},
        },
        {
            "trial_id": "low_drag",
            "params": {f"action_{i}": -0.2 for i in range(1, 8)},
            "scores": {"lift_mn": 10.0, "drag_mn": 5.0, "mean_reward": -5.0},
        },
    ]
    (tmp_path / "trials.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records)
    )
    assert (
        best_trial(tmp_path).trial_id == "high_ratio"
    ), "Lift over drag remains the default"
    assert (
        best_trial(tmp_path, objective="mean_reward").trial_id == "low_drag"
    ), "A drag_min run's best mean reward is its lowest drag"
    with pytest.raises(ValueError, match="Unknown foil objective"):
        best_trial(tmp_path, objective="drag")


@pytest.mark.parametrize("contents", [None, "", '{"scores": {}}'])
def test_requires_measured_trials(tmp_path: Path, contents: str | None) -> None:
    """Reject a missing file or a run without a finite force pair."""
    if contents is not None:
        (tmp_path / "trials.jsonl").write_text(contents)
    with pytest.raises(ValueError, match=r"recorded trials|trials\.jsonl"):
        best_trial(tmp_path)

"""Tests for foil-specific BEACON configuration and actuator constraints.

Check joint limits, shared solver settings and target clearance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments.foil_control.setup_v1 import metrics
from experiments.open_loop_optimization.foil_v1 import (
    config as foil_config,
)
from experiments.shared.composition import load_shared_config
from flowgames.actuation.shared.kstx06plus import tip_within_limit
from flowgames.actuation.sim.kstx06plus.foil import link_tip_mm


def test_search_parameters_have_explicit_normalized_units(
    tmp_path: Path,
) -> None:
    """Controls cannot be confused with degree-based joint trial records."""
    config = foil_config.beacon_config(tmp_path)
    assert config.params == {
        f"action_{i}": {"low": -1.0, "high": 1.0} for i in range(1, 8)
    }, "Every search uses the normalized action box"


def test_the_campaign_searches_the_seven_joints_within_their_range(
    tmp_path: Path,
) -> None:
    """Configure seven bounded joint angles and lift/drag outputs."""
    config = foil_config.beacon_config(tmp_path)

    assert config.params == {
        f"action_{i}": {
            "low": -1.0,
            "high": 1.0,
        }
        for i in range(1, 8)
    }, f"Expected seven bounded joint parameters, got {config.params}"
    assert config.outputs == [
        "lift_mn",
        "drag_mn",
    ], f"Expected lift and drag outputs, got {config.outputs}"

    defaults = load_shared_config("beacon")
    assert config.budget == defaults["budget"], "Shared search budget"
    assert config.init_size == defaults["init_size"], "Shared initial sample"
    assert (
        config.numerics.pool_bucket == defaults["numerics"]["pool_bucket"]
    ), "Shared numerical settings"




@pytest.mark.parametrize(
    ("angle", "admitted"),
    [(0.0, True), (5.0, False), (-5.0, False)],
    ids=["neutral", "all-plus-5", "all-minus-5"],
)
def test_a_pose_is_admissible_within_the_configured_clearance(
    angle: float, admitted: bool
) -> None:
    """Reject poses at all-positive or all-negative joint limits."""
    verdict = bool(tip_within_limit(np.full((1, 7), angle), 25.0)[0])

    assert verdict is admitted, (
        f"Every joint at {angle:+} deg must be "
        f"{'admitted' if admitted else 'refused'}"
    )


def test_the_wall_judges_each_pose_by_link_7s_tip() -> None:
    """Admissibility matches the lateral tip limit on both sides of center."""
    poses = np.random.default_rng(0).uniform(-5.0, 5.0, size=(2000, 7))

    verdicts = tip_within_limit(poses, 20.0)

    expected = np.abs(link_tip_mm(poses)[:, 1]) <= 20.0
    assert np.array_equal(
        verdicts, expected
    ), "Admissibility must match the lateral tip displacement"
    assert (
        0 < (~verdicts).sum() < len(poses)
    ), "The 20 mm constraint must accept some poses and reject others"


def test_lift_to_drag_floors_drag_at_1_mn_as_the_reward_does() -> None:
    """The objective scores each outcome as the reward scores a step."""
    outcomes = np.array([[160.0, 10.0], [5.0, 0.2], [-20.0, 4.0]])

    ratio = foil_config.lift_to_drag(outcomes)

    assert ratio == pytest.approx([16.0, 5.0, -5.0]), f"Got {ratio}"
    assert ratio[1] == metrics.lift_to_drag(5.0, 0.2), "As the reward floors it"


def test_a_beacon_runs_trials_are_read_back_in_order(tmp_path: Path) -> None:
    """Every trial of a run's trials.jsonl, as BEACON wrote it."""
    records = [
        {
            "trial_id": f"beacon_000{i}",
            "params": {f"action_{j}": float(i) / 10 for j in range(1, 8)},
            "scores": {"lift_mn": 10.0 * i, "drag_mn": 5.0},
            "extra": {"acquisition_mode": "init"},
        }
        for i in range(3)
    ]
    (tmp_path / "trials.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )

    trials = foil_config.read_trials(tmp_path)

    assert [t.trial_id for t in trials] == [
        r["trial_id"] for r in records
    ], f"Every trial, in order, got {trials}"
    assert trials[2].params == records[2]["params"], f"Got {trials[2]}"
    assert trials[2].scores == records[2]["scores"], f"Got {trials[2]}"


def test_a_folder_without_trials_is_not_a_start(tmp_path: Path) -> None:
    """Not a BEACON run: there is nothing to start from."""
    with pytest.raises(ValueError, match="recorded trials"):
        foil_config.read_trials(tmp_path)

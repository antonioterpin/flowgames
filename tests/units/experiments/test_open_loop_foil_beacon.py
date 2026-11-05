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
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
)
from experiments.shared.composition import load_shared_config
from flowgames.actuation.hw.kstx06plus.config import (
    JOINT_ANGLE_DEFAULT_DEG,
    JOINT_ANGLE_LIMIT_DEG,
)
from flowgames.actuation.shared.kstx06plus import tip_within_limit
from flowgames.actuation.sim.kstx06plus.foil import link_tip_mm


def test_the_campaign_searches_the_seven_joints_within_their_range(
    tmp_path: Path,
) -> None:
    """Configure seven bounded joint angles and lift/drag outputs."""
    config = foil_config.beacon_config(tmp_path)

    assert config.params == {
        f"joint_{i}": {
            "low": -JOINT_ANGLE_DEFAULT_DEG,
            "high": JOINT_ANGLE_DEFAULT_DEG,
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


@pytest.mark.parametrize("range_deg", [2.5, 7.5, JOINT_ANGLE_LIMIT_DEG])
def test_a_campaign_may_search_any_range_up_to_the_ceiling(
    tmp_path: Path, range_deg: float
) -> None:
    """The box follows the run's joint range, up to the 10 deg ceiling."""
    config = foil_config.beacon_config(
        tmp_path, foil=foil_config.load_foil_config(max_angle_deg=range_deg)
    )

    assert config.params == {
        f"joint_{i}": {"low": -range_deg, "high": range_deg}
        for i in range(1, 8)
    }, f"The box must be the 7 joints within {range_deg}, got {config.params}"


@pytest.mark.parametrize(
    "range_deg", [0.0, -5.0, math.nan, JOINT_ANGLE_LIMIT_DEG + 0.5]
)
def test_a_range_outside_the_joints_travel_is_refused(
    tmp_path: Path, range_deg: float
) -> None:
    """Above 0 and at most the ceiling: the joints could not go further."""
    with pytest.raises(ValueError, match="max_angle_deg"):
        foil_config.beacon_config(
            tmp_path, foil=foil_config.load_foil_config(max_angle_deg=range_deg)
        )


def test_a_campaign_may_model_two_other_outputs(tmp_path: Path) -> None:
    """The unsteady search models the logs of lift's and drag's spreads."""
    config = foil_config.beacon_config(
        tmp_path, outputs=foil_config.SPREAD_OUTPUTS
    )

    assert config.outputs == [
        "lift_log_spread",
        "drag_log_spread",
    ], f"BEACON models the spreads' logs, got {config.outputs}"
    assert (
        config.params == foil_config.joint_box()
    ), f"The same box, got {config.params}"


@pytest.mark.parametrize(
    ("angle", "admitted"),
    [(0.0, True), (5.0, False), (-5.0, False)],
    ids=["neutral", "all-plus-5", "all-minus-5"],
)
def test_a_pose_is_admissible_within_the_configured_clearance(
    angle: float, admitted: bool
) -> None:
    """Reject poses at all-positive or all-negative joint limits."""
    verdict = bool(
        tip_within_limit(
            np.full((1, 7), angle), foil_config.load_foil_config().wall_limit_mm
        )[0]
    )

    assert verdict is admitted, (
        f"Every joint at {angle:+} deg must be "
        f"{'admitted' if admitted else 'refused'}"
    )


def test_search_bounds_use_the_actuator_configuration(tmp_path: Path) -> None:
    """Narrowed joint limits apply to candidate generation as well as motion."""
    foil = foil_config.load_foil_config(max_angle_deg=2.0, wall_limit_mm=12.0)
    config = foil_config.beacon_config(tmp_path, foil=foil)
    assert all(
        b == {"low": -2.0, "high": 2.0} for b in config.params.values()
    ), "Configured joint bounds"
    poses = np.full((2, 7), 2.0)
    poses[1] *= -1
    assert not tip_within_limit(
        poses, foil.wall_limit_mm
    ).any(), "Configured clearance"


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


# --------------------------------------------------------------------- #
# The unsteady search's glue
# --------------------------------------------------------------------- #
def test_lift_spread_scores_each_outcome_by_lifts_spread_alone() -> None:
    """Each outcome's log of lift's spread; drag's is modelled, not scored."""
    outcomes = np.array([[1.0, 5.0], [2.0, -3.0], [0.5, 9.0]])

    score = foil_config.lift_spread(outcomes)

    assert score == pytest.approx([1.0, 2.0, 0.5]), f"Got {score}"


def test_a_search_for_lifts_spread_leaves_out_an_episode_without_one(
    tmp_path: Path,
) -> None:
    """Picks by lift's spread; a pose without spreads is kept, not modelled.

    BEACON models the spreads' logs and picks by the drawn log of lift's;
    a pose measured without them stays in the trials, out of the model.
    """
    rejected = {"count": 0}

    def evaluate(params: dict[str, float]) -> dict[str, float]:
        pose = np.array([params[j] for j in foil_config.JOINTS])
        if not rejected["count"]:
            rejected["count"] += 1
            return {"lift_log_spread": math.nan, "drag_log_spread": math.nan}
        return {
            "lift_log_spread": float(pose[0] / 5.0),
            "drag_log_spread": float(-pose[1] / 5.0),
        }

    settings = foil_config.beacon_config(
        tmp_path,
        outputs=foil_config.SPREAD_OUTPUTS,
        budget=7,
        init_size=4,
        candidate_pool_size=200,
        gp_n_iter=20,
    )
    result = BeaconSolver(
        settings,
        objective=foil_config.OBJECTIVES["lift_spread"],
        objective_name="lift_spread",
    ).run(evaluate)

    trials = result.trials
    assert len(trials) == 7, f"Every episode is kept, got {len(trials)}"
    assert math.isnan(
        trials[0].scores["lift_log_spread"]
    ), f"The first is the one without spreads, got {trials[0].scores}"
    picks = trials[4:]
    assert {t.extra["acquisition_mode"] for t in picks} == {
        "lift_spread"
    }, f"Picked by lift's spread, got {[t.extra for t in picks]}"
    assert all(
        set(t.extra["predicted"]) == set(foil_config.SPREAD_OUTPUTS)
        for t in picks
    ), f"Drawn from the spreads' logs, got {[t.extra for t in picks]}"
    assert all(
        t.trial_id.startswith("lift_spread_") for t in picks
    ), f"Named by the objective, got {[t.trial_id for t in picks]}"


def test_a_beacon_runs_trials_are_read_back_in_order(tmp_path: Path) -> None:
    """Every trial of a run's trials.jsonl, as BEACON wrote it."""
    records = [
        {
            "trial_id": f"beacon_000{i}",
            "params": {f"joint_{j}": float(i) for j in range(1, 8)},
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

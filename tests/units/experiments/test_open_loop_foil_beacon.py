"""Tests for foil-specific BEACON configuration and actuator constraints.

Check joint limits, shared solver settings and target clearance.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from experiments.open_loop_optimization.foil_v1 import (
    campaign,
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
    config = campaign.beacon_config(tmp_path)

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
    config = campaign.beacon_config(
        tmp_path, foil=campaign.load_foil_config(max_angle_deg=range_deg)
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
        campaign.beacon_config(
            tmp_path, foil=campaign.load_foil_config(max_angle_deg=range_deg)
        )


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
            np.full((1, 7), angle), campaign.load_foil_config().wall_limit_mm
        )[0]
    )

    assert verdict is admitted, (
        f"Every joint at {angle:+} deg must be "
        f"{'admitted' if admitted else 'refused'}"
    )


def test_search_bounds_use_the_actuator_configuration(tmp_path: Path) -> None:
    """Narrowed joint limits apply to candidate generation as well as motion."""
    foil = campaign.load_foil_config(max_angle_deg=2.0, wall_limit_mm=12.0)
    config = campaign.beacon_config(tmp_path, foil=foil)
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


# --------------------------------------------------------------------- #
# The L/D search's glue
# --------------------------------------------------------------------- #
def test_lift_to_drag_floors_drag_at_1_mn_as_the_reward_does() -> None:
    """The objective scores each outcome as the reward scores a step."""
    outcomes = np.array([[160.0, 10.0], [5.0, 0.2], [-20.0, 4.0]])

    ratio = campaign.lift_to_drag(outcomes)

    assert ratio == pytest.approx([16.0, 5.0, -5.0]), f"Got {ratio}"
    assert ratio[1] == optimum.lift_to_drag(5.0, 0.2), "As the reward floors it"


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

    trials = campaign.read_trials(tmp_path)

    assert [t.trial_id for t in trials] == [
        r["trial_id"] for r in records
    ], f"Every trial, in order, got {trials}"
    assert trials[2].params == records[2]["params"], f"Got {trials[2]}"
    assert trials[2].scores == records[2]["scores"], f"Got {trials[2]}"


def test_a_folder_without_trials_is_not_a_start(tmp_path: Path) -> None:
    """Not a BEACON run: there is nothing to start from."""
    with pytest.raises(ValueError, match=r"trials\.jsonl"):
        campaign.read_trials(tmp_path)


def test_offline_a_pose_is_admissible_while_the_model_is_sure_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At least the floor, at the water speed given: admitted."""
    speeds: list[float] = []

    def evaluate(
        sim_params: dict[str, object], angles: np.ndarray
    ) -> optimum.FoilPose:
        speeds.append(float(sim_params["water_speed_m_s"]))  # type: ignore[arg-type]
        sure = 1.0 - abs(float(angles[0])) / 10.0
        return optimum.FoilPose(tuple(angles), 10.0, 1.0, sure)

    monkeypatch.setattr(optimum, "evaluate", evaluate)
    poses = np.zeros((4, 7))
    poses[:, 0] = [0.0, 0.5, 1.5, -3.0]

    verdicts = campaign.confident(0.9, water_speed_m_s=0.3)(poses)

    assert verdicts.tolist() == [
        True,
        True,
        False,
        False,
    ], f"Sure of the poses within 1 deg on joint 1 only, got {verdicts}"
    assert set(speeds) == {0.3}, f"Scored at the speed given, got {speeds}"


def test_checks_combine_each_asked_only_about_the_poses_still_admitted() -> (
    None
):
    """The second check never sees a pose the first refused."""
    asked: list[np.ndarray] = []

    def first(poses: np.ndarray) -> np.ndarray:
        return poses[:, 0] <= 0.0

    def second(poses: np.ndarray) -> np.ndarray:
        asked.append(poses.copy())
        return poses[:, 1] <= 0.0

    poses = np.zeros((4, 7))
    poses[:, 0] = [-1.0, 1.0, -1.0, 1.0]
    poses[:, 1] = [-1.0, -1.0, 1.0, 1.0]

    verdicts = campaign.all_of(first, second)(poses)

    assert verdicts.tolist() == [True, False, False, False], f"Got {verdicts}"
    ((seen,),) = [asked]
    assert np.array_equal(
        seen, poses[[0, 2]]
    ), f"The second check sees only the first's admitted poses, got {seen}"


<<<<<<< HEAD
=======
def test_offline_a_pose_scores_as_the_foil_force_law_scores_it() -> None:
    """The same lift, drag and confidence as the offline optimum's."""
    pytest.importorskip("neuralfoil", reason="Requires the sim-foil extra")
    params = {f"joint_{i + 1}": angle for i, angle in enumerate(_POSE)}

    scores = campaign.offline_evaluator()(params)

    pose = optimum.evaluate(
        optimum.law_settings(optimum.WATER_SPEED_M_S), _POSE
    )
    assert scores == {
        "lift_mn": pose.lift_mn,
        "drag_mn": pose.drag_mn,
        "confidence": pose.confidence,
    }, f"Expected the law's {pose}, got {scores}"


def test_an_offline_campaign_runs_from_its_command_line(tmp_path: Path) -> None:
    """Every trial admissible, on the grid, scored; then its boundary."""
    pytest.importorskip("neuralfoil", reason="Requires the sim-foil extra")

    offline.main(
        [
            "--budget",
            "8",
            "--init-size",
            "5",
            "--candidate-pool-size",
            "100",
            "--gp-n-iter",
            "10",
            "--out",
            str(tmp_path),
        ]
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trials.jsonl").read_text().splitlines()
    ]
    assert len(records) == 8, f"The campaign spends its 8, got {len(records)}"
    poses = np.array(
        [[r["params"][f"joint_{i}"] for i in range(1, 8)] for r in records]
    )
    assert np.all(np.abs(poses) <= JOINT_ANGLE_DEFAULT_DEG + 1e-9), "In the box"
    assert np.all(
        np.abs(link_tip_mm(poses)[:, 1]) <= campaign.WALL_LIMIT_MM
    ), "Every pose must keep its tip within the wall"
    assert all(
        np.isfinite(r["scores"]["lift_mn"])
        and np.isfinite(r["scores"]["drag_mn"])
        for r in records
    ), "Every pose must be scored"
    assert (
        tmp_path / "boundary.csv"
    ).exists(), "The campaign draws its boundary"


# --------------------------------------------------------------------- #
# The L/D search's glue
# --------------------------------------------------------------------- #
def test_lift_to_drag_floors_drag_at_1_mn_as_the_reward_does() -> None:
    """The objective scores each outcome as the reward scores a step."""
    outcomes = np.array([[160.0, 10.0], [5.0, 0.2], [-20.0, 4.0]])

    ratio = campaign.lift_to_drag(outcomes)

    assert ratio == pytest.approx([16.0, 5.0, -5.0]), f"Got {ratio}"
    assert ratio[1] == optimum.lift_to_drag(5.0, 0.2), "As the reward floors it"
>>>>>>> a173bc0 (test: pin the L/D search starting fresh, never from a BEACON run)


def test_lift_to_drag_floors_drag_at_1_mn_as_the_reward_does() -> None:
    """The objective scores each outcome as the reward scores a step."""
    outcomes = np.array([[160.0, 10.0], [5.0, 0.2], [-20.0, 4.0]])

    ratio = campaign.lift_to_drag(outcomes)

    assert ratio == pytest.approx([16.0, 5.0, -5.0]), f"Got {ratio}"
    assert ratio[1] == optimum.lift_to_drag(5.0, 0.2), "As the reward floors it"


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

    trials = campaign.read_trials(tmp_path)

    assert [t.trial_id for t in trials] == [
        r["trial_id"] for r in records
    ], f"Every trial, in order, got {trials}"
    assert trials[2].params == records[2]["params"], f"Got {trials[2]}"
    assert trials[2].scores == records[2]["scores"], f"Got {trials[2]}"


def test_a_folder_without_trials_is_not_a_start(tmp_path: Path) -> None:
    """Not a BEACON run: there is nothing to start from."""
    with pytest.raises(ValueError, match=r"trials\.jsonl"):
        campaign.read_trials(tmp_path)


def test_offline_a_pose_is_admissible_while_the_model_is_sure_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At least the floor, at the water speed given: admitted."""
    speeds: list[float] = []

    def evaluate(
        sim_params: dict[str, object], angles: np.ndarray
    ) -> optimum.FoilPose:
        speeds.append(float(sim_params["water_speed_m_s"]))  # type: ignore[arg-type]
        sure = 1.0 - abs(float(angles[0])) / 10.0
        return optimum.FoilPose(tuple(angles), 10.0, 1.0, sure)

    monkeypatch.setattr(optimum, "evaluate", evaluate)
    poses = np.zeros((4, 7))
    poses[:, 0] = [0.0, 0.5, 1.5, -3.0]

    verdicts = campaign.confident(0.9, water_speed_m_s=0.3)(poses)

    assert verdicts.tolist() == [
        True,
        True,
        False,
        False,
    ], f"Sure of the poses within 1 deg on joint 1 only, got {verdicts}"
    assert set(speeds) == {0.3}, f"Scored at the speed given, got {speeds}"


def test_checks_combine_each_asked_only_about_the_poses_still_admitted() -> (
    None
):
    """The second check never sees a pose the first refused."""
    asked: list[np.ndarray] = []

    def first(poses: np.ndarray) -> np.ndarray:
        return poses[:, 0] <= 0.0

    def second(poses: np.ndarray) -> np.ndarray:
        asked.append(poses.copy())
        return poses[:, 1] <= 0.0

    poses = np.zeros((4, 7))
    poses[:, 0] = [-1.0, 1.0, -1.0, 1.0]
    poses[:, 1] = [-1.0, -1.0, 1.0, 1.0]

    verdicts = campaign.all_of(first, second)(poses)

    assert verdicts.tolist() == [True, False, False, False], f"Got {verdicts}"
    ((seen,),) = [asked]
    assert np.array_equal(
        seen, poses[[0, 2]]
    ), f"The second check sees only the first's admitted poses, got {seen}"


<<<<<<< HEAD
=======
def test_offline_a_pose_scores_as_the_foil_force_law_scores_it() -> None:
    """The same lift, drag and confidence as the offline optimum's."""
    pytest.importorskip("neuralfoil", reason="Requires the sim-foil extra")
    params = {f"joint_{i + 1}": angle for i, angle in enumerate(_POSE)}

    scores = campaign.offline_evaluator()(params)

    pose = optimum.evaluate(
        optimum.law_settings(optimum.WATER_SPEED_M_S), _POSE
    )
    assert scores == {
        "lift_mn": pose.lift_mn,
        "drag_mn": pose.drag_mn,
        "confidence": pose.confidence,
    }, f"Expected the law's {pose}, got {scores}"


def test_an_offline_campaign_runs_from_its_command_line(tmp_path: Path) -> None:
    """Every trial admissible, on the grid, scored; then its boundary."""
    pytest.importorskip("neuralfoil", reason="Requires the sim-foil extra")

    offline.main(
        [
            "--budget",
            "8",
            "--init-size",
            "5",
            "--candidate-pool-size",
            "100",
            "--gp-n-iter",
            "10",
            "--out",
            str(tmp_path),
        ]
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trials.jsonl").read_text().splitlines()
    ]
    assert len(records) == 8, f"The campaign spends its 8, got {len(records)}"
    poses = np.array(
        [[r["params"][f"joint_{i}"] for i in range(1, 8)] for r in records]
    )
    assert np.all(np.abs(poses) <= JOINT_ANGLE_DEFAULT_DEG + 1e-9), "In the box"
    assert np.all(
        np.abs(link_tip_mm(poses)[:, 1]) <= campaign.WALL_LIMIT_MM
    ), "Every pose must keep its tip within the wall"
    assert all(
        np.isfinite(r["scores"]["lift_mn"])
        and np.isfinite(r["scores"]["drag_mn"])
        for r in records
    ), "Every pose must be scored"
    assert (
        tmp_path / "boundary.csv"
    ).exists(), "The campaign draws its boundary"


# --------------------------------------------------------------------- #
# The L/D search's glue
# --------------------------------------------------------------------- #
def test_lift_to_drag_floors_drag_at_1_mn_as_the_reward_does() -> None:
    """The objective scores each outcome as the reward scores a step."""
    outcomes = np.array([[160.0, 10.0], [5.0, 0.2], [-20.0, 4.0]])

    ratio = campaign.lift_to_drag(outcomes)

    assert ratio == pytest.approx([16.0, 5.0, -5.0]), f"Got {ratio}"
    assert ratio[1] == optimum.lift_to_drag(5.0, 0.2), "As the reward floors it"
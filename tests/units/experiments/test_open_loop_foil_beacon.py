"""Tests for the foil's BEACON campaign (open_loop_optimization, foil_v1).

BEACON searches the KSTX06plus foil's seven joint angles, each within
the joints' 5 deg ceiling on a 0.2 deg grid, for poses whose lift and
drag fill the load cell's output space. A pose is admissible while link
7's tip stays within 25 mm of the centreline, either side. Offline, a
pose is scored with the foil_force law, as the offline optimum scores
it, and the campaign ends with the boundary of what it measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gpytorch", reason="Requires the beacon extra")

from experiments.open_loop_optimization.foil_v1 import (
    campaign,
    offline,
)

from experiments.foil_control.setup_v1 import optimum
from flowgames.actuation.hw.kstx06plus.config import (
    JOINT_ANGLE_LIMIT_DEG,
)
from flowgames.actuation.sim.kstx06plus.foil import link_tip_mm

_POSE = [5.0, 1.4, -5.0, -5.0, -2.4, 5.0, 5.0]


def test_the_campaign_searches_the_seven_joints_within_their_ceiling(
    tmp_path: Path,
) -> None:
    """joint_1 to joint_7, each within 5 deg; lift and drag; the defaults."""
    config = campaign.beacon_config(tmp_path)

    assert config.params == {
        f"joint_{i}": {
            "low": -JOINT_ANGLE_LIMIT_DEG,
            "high": JOINT_ANGLE_LIMIT_DEG,
        }
        for i in range(1, 8)
    }, f"The box is the 7 joints within their ceiling, got {config.params}"
    assert config.outputs == [
        "lift_mn",
        "drag_mn",
    ], f"BEACON fills lift and drag, got {config.outputs}"
    defaults = (
        config.budget,
        config.init_size,
        config.candidate_pool_size,
        config.novelty_k,
        config.gp_n_iter,
        config.gp_lr,
        config.grid_step,
        config.seed,
    )
    assert defaults == (
        500,
        40,
        5000,
        5,
        100,
        0.1,
        0.2,
        0,
    ), f"Unexpected campaign defaults {defaults}"


@pytest.mark.parametrize(
    ("angle", "admitted"),
    [(0.0, True), (5.0, False), (-5.0, False)],
    ids=["neutral", "all-plus-5", "all-minus-5"],
)
def test_a_pose_is_admissible_while_its_tip_stays_within_25_mm(
    angle: float, admitted: bool
) -> None:
    """Every joint at its ceiling puts the tip 38.675 mm out: refused."""
    clear = campaign.trailing_edge_clear()

    verdict = bool(clear(np.full((1, 7), angle))[0])

    assert verdict is admitted, (
        f"Every joint at {angle:+} deg must be "
        f"{'admitted' if admitted else 'refused'}"
    )


def test_the_wall_judges_each_pose_by_link_7s_tip() -> None:
    """Admitted exactly when the tip is within the limit, either side."""
    poses = np.random.default_rng(0).uniform(-5.0, 5.0, size=(2000, 7))

    verdicts = campaign.trailing_edge_clear(20.0)(poses)

    expected = np.abs(link_tip_mm(poses)[:, 1]) <= 20.0
    assert np.array_equal(verdicts, expected), "The wall must follow the tip"
    assert 0 < (~verdicts).sum() < len(poses), "Some poses pass 20 mm, not all"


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
    assert np.all(np.abs(poses) <= JOINT_ANGLE_LIMIT_DEG + 1e-9), "In the box"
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

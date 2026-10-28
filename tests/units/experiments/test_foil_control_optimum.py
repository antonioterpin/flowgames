"""Reference pose search and force scoring tests.

Check bounded optimization and reproducibility against a known objective,
then compare scoring with the simulated force law. NeuralFoil tests require
the simulation extra.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from experiments.foil_control.setup_v1 import optimum
from flowgames.actuation.sim.kstx06plus.actuator import shape_payload
from flowgames.actuation.sim.kstx06plus.foil import link_tip_mm
from flowgames.sim_water_channel import foil_force
from flowgames.sim_water_channel.foil_force import shape_forces

# The best pose NeuralFoil gave at 0.21312 m/s (seeds 0 and 1 agree),
# rounded.
_BEST_POSE = (5.0, 1.45, -5.0, -5.0, -2.32, 5.0, 5.0)
_POSE = (1.0, 2.0, 0.0, -1.0, 0.0, 1.0, 0.0)


def _bowl(top: Sequence[float]) -> Callable[[np.ndarray], float]:
    """A score whose highest point is ``top``, falling off all round."""
    return lambda angles: -float(np.sum((angles - np.asarray(top)) ** 2))


def _chordy(
    _sim_params: dict[str, Any],
) -> foil_force.CoefficientModel:
    """A fake model whose CL follows the chord, so each pose scores apart."""

    def model(
        _coordinates: np.ndarray, reynolds: float
    ) -> tuple[float, float, float]:
        return reynolds / 1e5, 0.05, 0.8

    return model


@pytest.fixture
def chordy(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The law's settings with the chordy model, registered as 'chordy'."""
    monkeypatch.setitem(foil_force.AERO_MODELS, "chordy", _chordy)
    return {
        "actuator_key": "foil",
        "water_speed_m_s": 0.21,
        "aero_model": "chordy",
    }


# --------------------------------------------------------------------- #
# The search
# --------------------------------------------------------------------- #
def test_the_search_finds_the_top_of_a_bowl() -> None:
    """A score with a known best pose inside the limits: found."""
    top = (2.0, -1.0, 3.0, 0.0, -2.0, 1.0, 4.0)

    best = optimum.search(_bowl(top))

    assert best == pytest.approx(
        top, abs=1e-6
    ), f"The search must find the bowl's top {top}, got {best}"


def test_the_search_stays_within_the_joints_limits() -> None:
    """A best pose beyond ±5 deg is met at the limit, never passed.

    ±5 deg is the joints' default range: the search keeps to it even
    though a run may widen the joints up to their 10 deg ceiling.
    """
    top = (8.0, -9.0, 3.0, 0.0, 6.0, -5.5, 1.0)

    best = optimum.search(_bowl(top))

    assert (
        optimum.JOINT_LIMIT_DEG == 5.0
    ), f"The search box is the default 5 deg, got {optimum.JOINT_LIMIT_DEG}"
    assert np.all(
        np.abs(best) <= optimum.JOINT_LIMIT_DEG
    ), f"Every joint must stay within ±5 deg, got {best}"
    assert best == pytest.approx(
        (5.0, -5.0, 3.0, 0.0, 5.0, -5.0, 1.0), abs=1e-6
    ), f"Joints beyond the limit must stop on it, got {best}"


def test_the_search_box_may_widen_to_the_joints_ceiling() -> None:
    """At ±10 deg, the joints' ceiling, a top within it is found."""
    top = (8.0, -9.0, 3.0, 0.0, 6.0, -5.5, 1.0)

    best = optimum.search(_bowl(top), joint_limit_deg=10.0)

    assert best == pytest.approx(
        top, abs=1e-6
    ), f"The search must find the bowl's top {top} within ±10 deg, got {best}"


@pytest.mark.parametrize("limit", [0.0, 10.5], ids=["none", "past-ceiling"])
def test_the_search_box_must_be_within_the_joints_ceiling(limit: float) -> None:
    """A box of no width, or past the joints' 10 deg, is refused."""
    with pytest.raises(ValueError, match="joint_limit_deg"):
        optimum.search(_bowl((0.0,) * 7), joint_limit_deg=limit)


def test_the_search_keeps_link_7s_tip_within_a_wall() -> None:
    """A top past the wall is met on it: the tip stops at the wall."""
    top = (5.0,) * 7
    assert (
        abs(link_tip_mm(top)[1]) > 30.0
    ), "The bowl's top must put the tip well past the wall"

    best = optimum.search(_bowl(top), wall_limit_mm=25.0, maxiter=30)

    tip = float(link_tip_mm(best)[1])
    assert abs(tip) <= 25.0 + 1e-3, f"The tip must stay within 25 mm: {tip}"
    assert abs(tip) == pytest.approx(
        25.0, abs=0.1
    ), f"Pulled outward, the best pose must sit on the wall: {tip}"


def test_the_search_keeps_to_the_poses_it_is_sure_of() -> None:
    """A top where the confidence is below the floor is met on the floor."""
    top = (4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def confidence(angles: np.ndarray) -> float:
        return 1.0 - float(angles[0]) / 10.0

    best = optimum.search(
        _bowl(top), confidence=confidence, confidence_floor=0.9, maxiter=30
    )

    assert (
        confidence(best) >= 0.9 - 1e-6
    ), f"The best pose must be one the search is sure of: {best}"
    assert best[0] == pytest.approx(
        1.0, abs=0.05
    ), f"Pulled past the floor, the best pose must sit on it: {best}"


def test_the_search_is_repeatable_with_its_seed() -> None:
    """The same seed gives the same pose, so a result can be rerun."""
    score = _bowl((2.0, -1.0, 3.0, 0.0, -2.0, 1.0, 4.0))

    first = optimum.search(score, seed=3)
    again = optimum.search(score, seed=3)

    assert np.array_equal(first, again), f"{first} then {again}"


# --------------------------------------------------------------------- #
# A pose's score
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("lift", "drag", "expected"),
    [(10.0, 5.0, 2.0), (-10.0, 5.0, -2.0), (10.0, 0.5, 10.0)],
    ids=["lift", "push-down", "drag-floored"],
)
def test_lift_to_drag_floors_drag_at_1_mn(
    lift: float, drag: float, expected: float
) -> None:
    """Lift over drag, as the reward will compute it: drag at least 1 mN."""
    assert optimum.lift_to_drag(lift, drag) == pytest.approx(
        expected
    ), f"lift {lift}, drag {drag} must score {expected}"


def test_a_pose_is_scored_with_the_runs_own_forces(
    chordy: dict[str, Any],
) -> None:
    """The twin's push through the foil_force law, as in a run."""
    pose = optimum.evaluate(chordy, _POSE)

    forces = shape_forces(chordy, shape_payload(_POSE))
    assert pose.joint_angles_deg == _POSE, "The pose keeps its angles"
    assert (pose.lift_mn, pose.drag_mn, pose.confidence) == (
        forces.lift_mn,
        forces.drag_mn,
        forces.confidence,
    ), f"The run's own forces, {forces}, got {pose}"
    assert pose.lift_to_drag == optimum.lift_to_drag(
        forces.lift_mn, forces.drag_mn
    ), "The pose's score is its lift over drag"


def test_the_best_pose_is_the_search_over_lift_to_drag(
    chordy: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The search is given each pose's lift over drag, and its seed."""
    seen: dict[str, Any] = {}

    def search(
        score: Callable[[np.ndarray], float],
        *,
        seed: int,
        maxiter: int,
        joint_limit_deg: float,
        wall_limit_mm: float | None,
        confidence: Callable[[np.ndarray], float] | None,
        confidence_floor: float,
    ) -> np.ndarray:
        seen.update(
            score=score,
            seed=seed,
            maxiter=maxiter,
            joint_limit_deg=joint_limit_deg,
            wall_limit_mm=wall_limit_mm,
            confidence=confidence,
            confidence_floor=confidence_floor,
        )
        return np.array(_POSE)

    monkeypatch.setattr(optimum, "search", search)

    best = optimum.best_lift_to_drag(
        chordy,
        seed=4,
        maxiter=9,
        joint_limit_deg=10.0,
        wall_limit_mm=30.0,
        confidence_floor=0.95,
    )

    assert (
        seen["seed"],
        seen["maxiter"],
        seen["joint_limit_deg"],
        seen["wall_limit_mm"],
        seen["confidence_floor"],
    ) == (4, 9, 10.0, 30.0, 0.95), f"Got {seen}"
    for pose in (_POSE, _BEST_POSE):
        assert seen["score"](np.array(pose)) == pytest.approx(
            optimum.evaluate(chordy, pose).lift_to_drag
        ), f"The search must score {pose} by its lift over drag"
        assert seen["confidence"](np.array(pose)) == pytest.approx(
            optimum.evaluate(chordy, pose).confidence
        ), f"The search must judge {pose} by the model's confidence"
    assert best == optimum.evaluate(
        chordy, _POSE
    ), f"The best pose is the search's, scored, got {best}"


def test_without_a_floor_the_search_trusts_every_pose(
    chordy: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No confidence floor: the search is given no confidence to keep to."""
    seen: dict[str, Any] = {}

    def search(
        score: Callable[[np.ndarray], float], **kwargs: Any
    ) -> np.ndarray:
        seen.update(kwargs)
        return np.array(_POSE)

    monkeypatch.setattr(optimum, "search", search)

    optimum.best_lift_to_drag(chordy)

    assert seen["confidence"] is None, f"Got {seen}"


# --------------------------------------------------------------------- #
# The command line
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("argv", "speed", "seed", "box", "wall", "floor"),
    [
        ([], 0.21312, 0, 5.0, 25.0, 0.9),
        (
            [
                "--water-speed",
                "0.3",
                "--seed",
                "2",
                "--joint-limit",
                "10",
                "--wall-limit",
                "30",
                "--confidence-floor",
                "0.99",
            ],
            0.3,
            2,
            10.0,
            30.0,
            0.99,
        ),
    ],
    ids=["defaults", "given"],
)
def test_the_command_line_searches_with_neuralfoil_at_the_speed_given(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    speed: float,
    seed: int,
    box: float,
    wall: float,
    floor: float,
) -> None:
    """Defaults: 0.21312 m/s, seed 0, ±5 deg, the setup's 25 mm wall, 0.9.

    It prints the pose, its box, wall and floor, and where link 7's tip
    sits.
    """
    calls: list[
        tuple[dict[str, Any], int, float, float | None, float | None]
    ] = []

    def best_lift_to_drag(
        sim_params: dict[str, Any],
        *,
        seed: int,
        joint_limit_deg: float,
        wall_limit_mm: float | None,
        confidence_floor: float | None,
    ) -> optimum.FoilPose:
        calls.append(
            (sim_params, seed, joint_limit_deg, wall_limit_mm, confidence_floor)
        )
        return optimum.FoilPose(_BEST_POSE, 158.97, 9.925, 0.99)

    monkeypatch.setattr(optimum, "best_lift_to_drag", best_lift_to_drag)

    optimum.main(argv)

    ((sim_params, used_seed, used_box, used_wall, used_floor),) = calls
    assert sim_params["water_speed_m_s"] == speed, f"Got {sim_params}"
    assert sim_params["aero_model"] == "neuralfoil", f"Got {sim_params}"
    assert used_seed == seed, f"The seed must be {seed}, got {used_seed}"
    assert (used_box, used_wall, used_floor) == (box, wall, floor), (
        f"The box must be ±{box} deg, the wall {wall} mm and the floor "
        f"{floor}, got {calls}"
    )
    printed = capsys.readouterr().out
    for shown in (
        "+5.00 +1.45 -5.00 -5.00 -2.32 +5.00 +5.00",
        f"±{box:g} deg",
        f"{wall:g} mm",
        f"confidence at least {floor:g}",
        "tip -2.7 mm",
        "159.0 mN",
        "9.9 mN",
        "L/D 16.02",
        "confidence 0.99",
    ):
        assert shown in printed, f"{shown!r} must be printed: {printed!r}"


# --------------------------------------------------------------------- #
# NeuralFoil itself
# --------------------------------------------------------------------- #
def test_neuralfoils_best_pose_at_the_setups_water_speed() -> None:
    """The best pose found at 0.21312 m/s: L/D 16.02; neutral gives about 0.

    The S-shaped pose has five joints on their limits, and NeuralFoil is
    sure of it. If NeuralFoil or the geometry changes, rerun the search.
    """
    pytest.importorskip("neuralfoil")
    sim_params = optimum.law_settings(optimum.WATER_SPEED_M_S)

    best = optimum.evaluate(sim_params, _BEST_POSE)
    neutral = optimum.evaluate(sim_params, (0.0,) * 7)

    assert best.lift_to_drag == pytest.approx(
        16.02, abs=0.05
    ), f"The best pose's L/D must be 16.02, got {best}"
    assert best.confidence > 0.9, f"NeuralFoil must be sure, got {best}"
    assert (
        abs(neutral.lift_to_drag) < 1.0
    ), f"The neutral foil barely lifts, got {neutral}"

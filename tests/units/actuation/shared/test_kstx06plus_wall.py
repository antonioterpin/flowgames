"""Shared foil target scaling and episode logging.

Cover valid and invalid targets, uniform scaling, boundary precision,
mirrored poses and malformed inputs. ``SoftWall.guard`` scales each tick's
pose the same way, quietly, saying only the first pose it holds back.
"""

import math
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.shared import kstx06plus_wall as wall_module
from flowgames.actuation.shared.kstx06plus import link_tip_mm
from flowgames.actuation.shared.kstx06plus_wall import (
    WALL_SCALE_TOLERANCE,
    SoftWall,
    scale_into_wall,
)

WALL_MM = 25.0
# A reference pose: every joint bent the same way, tip at -47.65 mm.
OUTSIDE = [9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0]
# Joints past 5 deg bending opposite ways: the tip stays at -7.9 mm.
ALTERNATING = [8.0, -9.0, 9.0, -8.0, 7.0, -6.0, 5.0]


def _tip(pose: np.ndarray) -> float:
    """Link 7's tip across the foil, mm."""
    return float(link_tip_mm(pose)[1])


@pytest.mark.parametrize(
    "pose", [[0.0] * 7, ALTERNATING], ids=["neutral", "alternating"]
)
def test_a_pose_inside_the_wall_is_sent_as_it_is(pose: list[float]) -> None:
    """Factor 1, the very angles asked for."""
    scaled, factor = scale_into_wall(pose, WALL_MM)

    assert factor == 1.0, f"A pose inside must not be scaled, got {factor}"
    np.testing.assert_array_equal(
        scaled, pose, err_msg="A pose inside must come back unchanged"
    )


def test_a_pose_outside_comes_back_on_the_wall_from_inside() -> None:
    """The tip lands on 25 mm, never past it, within the halving's precision."""
    scaled, _ = scale_into_wall(OUTSIDE, WALL_MM)

    tip = abs(_tip(scaled))
    assert tip <= WALL_MM, f"The tip must not be past the wall, got {tip} mm"
    assert tip >= WALL_MM - 1e-3, f"The tip must reach the wall, got {tip} mm"


def test_every_joint_is_scaled_by_the_same_factor() -> None:
    """The pose keeps its direction: each joint's sign and their ratios."""
    scaled, factor = scale_into_wall(OUTSIDE, WALL_MM)

    assert (
        0.0 < factor < 1.0
    ), f"A pose outside must be scaled down, got {factor}"
    np.testing.assert_allclose(
        scaled,
        factor * np.asarray(OUTSIDE),
        err_msg="The pose sent must be the factor times the pose asked for",
    )


def test_reference_pose() -> None:
    """[9, 6, 8, 3, 7, 2, 5] deg: tip -47.65 mm, factor 0.502277, tip -25 mm."""
    scaled, factor = scale_into_wall(OUTSIDE, WALL_MM)

    assert factor == pytest.approx(
        0.502277, abs=2 * WALL_SCALE_TOLERANCE
    ), f"A reference pose's factor is 0.502277, got {factor}"
    assert _tip(scaled) == pytest.approx(
        -25.0, abs=1e-3
    ), f"Its tip must land on -25 mm, got {_tip(scaled)}"


def test_the_factor_is_found_to_the_tolerance() -> None:
    """For a monotone reference pose, the boundary is found to tolerance."""
    _, factor = scale_into_wall(OUTSIDE, WALL_MM)

    beyond = (factor + 2 * WALL_SCALE_TOLERANCE) * np.asarray(OUTSIDE)
    assert (
        abs(_tip(beyond)) > WALL_MM
    ), "A step beyond this boundary must exceed the limit"


def test_either_side_of_the_centreline() -> None:
    """The mirrored pose is scaled by the same factor, its tip at +25 mm."""
    mirrored = [-angle for angle in OUTSIDE]

    scaled, factor = scale_into_wall(mirrored, WALL_MM)
    _, factor_original = scale_into_wall(OUTSIDE, WALL_MM)

    assert factor == pytest.approx(
        factor_original, abs=WALL_SCALE_TOLERANCE
    ), f"Mirroring must not change the factor: {factor} vs {factor_original}"
    assert _tip(scaled) == pytest.approx(
        25.0, abs=1e-3
    ), f"The mirrored tip must land on +25 mm, got {_tip(scaled)}"


def test_random_poses_in_a_10_deg_box_all_end_inside() -> None:
    """200 random poses: every one ends inside, and every scaled one on it."""
    poses = np.random.default_rng(0).uniform(-10.0, 10.0, size=(200, 7))

    for pose in poses:
        scaled, factor = scale_into_wall(pose, WALL_MM)
        tip = abs(_tip(scaled))
        assert tip <= WALL_MM, f"{pose} ended past the wall at {tip} mm"
        assert np.all(np.abs(scaled) <= np.abs(pose)), f"{pose} left its box"
        if factor < 1.0:
            assert tip >= WALL_MM - 1e-3, f"{pose} was scaled short of the wall"


def test_another_wall() -> None:
    """The wall is a parameter: at 10 mm the same pose is scaled further."""
    scaled, factor = scale_into_wall(OUTSIDE, 10.0)

    assert factor < 0.5, f"A tighter wall must scale more, got {factor}"
    assert _tip(scaled) == pytest.approx(
        -10.0, abs=1e-3
    ), f"The tip must land on -10 mm, got {_tip(scaled)}"


def test_the_pose_asked_for_is_not_changed() -> None:
    """The caller's array is left as it was."""
    pose = np.asarray(OUTSIDE)

    scale_into_wall(pose, WALL_MM)

    np.testing.assert_array_equal(
        pose, OUTSIDE, err_msg="The input was changed"
    )


@pytest.mark.parametrize(
    ("pose", "wall", "match"),
    [
        ([0.0] * 6, WALL_MM, "7 finite joint angles"),
        ([0.0] * 8, WALL_MM, "7 finite joint angles"),
        ([math.nan] + [0.0] * 6, WALL_MM, "7 finite joint angles"),
        ([0.0] * 7, 0.0, "wall_limit_mm must be a positive"),
        ([0.0] * 7, -25.0, "wall_limit_mm must be a positive"),
        ([0.0] * 7, math.inf, "wall_limit_mm must be a positive"),
    ],
    ids=[
        "six",
        "eight",
        "nan-angle",
        "zero-wall",
        "negative-wall",
        "infinite-wall",
    ],
)
def test_malformed_input_is_refused(
    pose: list[float], wall: float, match: str
) -> None:
    """A pose that is not 7 finite angles, or a wall that is not a length."""
    with pytest.raises(ValueError, match=match):
        scale_into_wall(pose, wall)


# --------------------------------------------------------------------- #
# SoftWall: a driver's wall
# --------------------------------------------------------------------- #
def _record_log_values(
    monkeypatch: pytest.MonkeyPatch, episode_start_time: float | None
) -> list[dict[str, Any]]:
    """Every value the wall logs through ``log_value``, an episode or not."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        wall_module, "log_value", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(
        wall_module.logging_state, "episode_start_time", episode_start_time
    )
    return calls


@pytest.fixture
def logged_values(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every value the wall logs, within an episode of a run."""
    return _record_log_values(monkeypatch, episode_start_time=0.0)


def test_outside_an_episode_nothing_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The operator tool or a test: no episode, so no value, and no failure.

    log_value requires an episode's start whenever episodic logging is on,
    as it is by default outside a run's launcher.
    """
    calls = _record_log_values(monkeypatch, episode_start_time=None)

    SoftWall("foil", WALL_MM, MagicMock()).fit(OUTSIDE)

    assert calls == [], f"Nothing may be logged outside an episode: {calls}"


def test_a_drivers_wall_fits_a_pose_and_logs_its_factor(
    logged_values: list[dict[str, Any]],
) -> None:
    """Each pose fitted, each factor logged as an episodic <name>/wall_scale."""
    soft_wall = SoftWall("foil", WALL_MM, MagicMock())

    inside, factor_inside = soft_wall.fit(ALTERNATING)
    outside, factor_outside = soft_wall.fit(OUTSIDE)

    np.testing.assert_array_equal(
        inside, ALTERNATING, err_msg="A pose inside must be sent as asked"
    )
    expected, expected_factor = scale_into_wall(OUTSIDE, WALL_MM)
    np.testing.assert_allclose(
        outside, expected, err_msg="A pose outside must be scaled into the wall"
    )
    assert (factor_inside, factor_outside) == (
        1.0,
        expected_factor,
    ), f"Unexpected factors {factor_inside}, {factor_outside}"
    assert logged_values == [
        {"value": 1.0, "prefix": "foil/wall_scale", "logger_type": "episodic"},
        {
            "value": expected_factor,
            "prefix": "foil/wall_scale",
            "logger_type": "episodic",
        },
    ], f"Every factor must be logged, got {logged_values}"


def test_the_first_scaled_pose_is_logged_once(
    logged_values: list[dict[str, Any]],
) -> None:
    """One line the first time, naming the wall; later ones only as values."""
    logger = MagicMock()
    soft_wall = SoftWall("foil", WALL_MM, logger)

    soft_wall.fit(ALTERNATING)
    assert not logger.info.called, "A pose inside must not be announced"
    soft_wall.fit(OUTSIDE)
    soft_wall.fit(OUTSIDE)

    lines = [str(call.args[0]) for call in logger.info.call_args_list]
    assert len(lines) == 1, f"Log only the first scaled pose, got {lines}"
    assert (
        f"wall_limit_mm={WALL_MM:g} mm" in lines[0]
    ), f"The line must name the wall: {lines[0]}"
    assert (
        "foil/wall_scale" in lines[0]
    ), f"The line must say where the factors go: {lines[0]}"


def test_a_drivers_wall_guards_each_ticks_pose_quietly(
    logged_values: list[dict[str, Any]],
) -> None:
    """Scaled as fit scales it, with no value logged per 10 ms tick.

    The first pose held back is said once, apart from fit's own line.
    """
    logger = MagicMock()
    soft_wall = SoftWall("foil", WALL_MM, logger)

    inside, factor_inside = soft_wall.guard(ALTERNATING)
    assert not logger.info.called, "A pose inside must not be announced"
    outside, factor_outside = soft_wall.guard(OUTSIDE)
    soft_wall.guard(OUTSIDE)
    soft_wall.fit(OUTSIDE)

    np.testing.assert_array_equal(
        inside, ALTERNATING, err_msg="A pose inside must be sent as it is"
    )
    expected, expected_factor = scale_into_wall(OUTSIDE, WALL_MM)
    np.testing.assert_allclose(
        outside, expected, err_msg="A pose outside must be scaled into the wall"
    )
    assert (factor_inside, factor_outside) == (
        1.0,
        expected_factor,
    ), f"Unexpected factors {factor_inside}, {factor_outside}"
    assert len(logged_values) == 1, (
        "Only fit logs a factor; guarding each tick must log none, got "
        f"{logged_values}"
    )
    lines = [str(call.args[0]) for call in logger.info.call_args_list]
    held = [line for line in lines if "setpoint" in line]
    assert len(held) == 1, f"The first pose held back is said once: {lines}"
    assert "25 mm" in held[0], f"The line must name the wall: {held[0]}"
    assert len(lines) == 2, f"fit must still say its own line: {lines}"

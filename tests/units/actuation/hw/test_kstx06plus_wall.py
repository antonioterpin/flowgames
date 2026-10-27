"""The KSTX06plus soft wall: a pose scaled toward neutral until it fits.

A pose whose link 7 tip lies within the wall is sent as it is. One past it
is scaled, every joint by the same factor, by the largest factor that keeps
the tip within the wall; neutral always fits, and the tip crosses the wall
once along the way, so halving the factor finds it. These tests pin that a
pose inside comes back unchanged, that a pose outside comes back on the
wall from its inside, along the same direction and within the box, the
worked example of the design notes, that either side of the centreline
works, and that malformed input is refused.
"""

import math

import numpy as np
import pytest
from flowgames.actuation.hw.kstx06plus.wall import (
    WALL_SCALE_TOLERANCE,
    scale_into_wall,
)

from flowgames.actuation.sim.kstx06plus.foil import link_tip_mm

WALL_MM = 25.0
# The worked example: every joint bent the same way, tip at -47.65 mm.
OUTSIDE = [9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0]
# Joints past 5 deg bending opposite ways: the tip stays at -7.9 mm.
EXOTIC = [8.0, -9.0, 9.0, -8.0, 7.0, -6.0, 5.0]


def _tip(pose: np.ndarray) -> float:
    """Link 7's tip across the foil, mm."""
    return float(link_tip_mm(pose)[1])


@pytest.mark.parametrize("pose", [[0.0] * 7, EXOTIC], ids=["neutral", "exotic"])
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


def test_the_worked_example() -> None:
    """[9, 6, 8, 3, 7, 2, 5] deg: tip -47.65 mm, factor 0.502277, tip -25 mm."""
    scaled, factor = scale_into_wall(OUTSIDE, WALL_MM)

    assert factor == pytest.approx(
        0.502277, abs=2 * WALL_SCALE_TOLERANCE
    ), f"The worked example's factor is 0.502277, got {factor}"
    assert _tip(scaled) == pytest.approx(
        -25.0, abs=1e-3
    ), f"Its tip must land on -25 mm, got {_tip(scaled)}"


def test_the_factor_is_found_to_the_tolerance() -> None:
    """Halving stops within a millionth: a step further out is past the wall."""
    _, factor = scale_into_wall(OUTSIDE, WALL_MM)

    assert WALL_SCALE_TOLERANCE == 1e-6, "The agreed precision"
    beyond = (factor + 2 * WALL_SCALE_TOLERANCE) * np.asarray(OUTSIDE)
    assert (
        abs(_tip(beyond)) > WALL_MM
    ), "The factor must be the largest that fits"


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

"""Tests for the KSTX06plus foil geometry: seven joint angles to a shape.

The simulated KSTX06plus turns its joint angles into the foil's shape -- the
chord, the span and 101 profile points at unit chord -- which the water
channel's force law reads. These tests pin it to reference shapes, pose
by pose, from ``tests/support/kstx06plus_foil_reference.py``. They then
pin what the rest of the chain relies on: the setup's 125 mm neutral
chord, the skin's 86 mm span, and 101 points closing at the trailing
edge. Anything but seven finite angles is refused. And they pin which
way a positive angle turns: every joint at +5 deg lifts the leading edge
above the trailing edge. Last, link 7's tip: straight ahead of joint 1 at
the neutral pose, 38.675 mm to either side with every joint at its 5 deg
ceiling, the same for a batch of poses as for each alone.
"""

import math
from typing import Any

import numpy as np
import pytest

from flowgames.actuation.sim.kstx06plus.foil import foil_shape, link_tip_mm
from tests.support.kstx06plus_foil_reference import (
    POSES,
    SPAN_M,
    ReferencePose,
)

_POSE_NAMES = [pose.name for pose in POSES]
_S_SHAPE = [2.0, 2.0, 2.0, 1.0, -1.0, -2.0, -3.0]


@pytest.mark.parametrize("pose", POSES, ids=_POSE_NAMES)
def test_shape_matches_the_reference(pose: ReferencePose) -> None:
    """Each reference pose gives its reference chord and profile."""
    shape = foil_shape(pose.joint_angles_deg)

    assert shape.chord_m == pytest.approx(
        pose.chord_m, abs=1e-12
    ), "The chord must match the reference for the same pose"
    np.testing.assert_allclose(
        shape.coordinates,
        np.array(pose.coordinates),
        rtol=0.0,
        atol=1e-9,
        err_msg="The profile must match the reference for the same pose",
    )


def test_neutral_chord_is_the_setups_125_mm() -> None:
    """With every joint at 0 deg the chord is the setup's measured 125 mm."""
    assert foil_shape([0.0] * 7).chord_m == pytest.approx(
        0.125, abs=1e-12
    ), "The neutral foil must have the setup's 125 mm chord"


@pytest.mark.parametrize("pose", POSES, ids=_POSE_NAMES)
def test_span_is_the_skins_86_mm(pose: ReferencePose) -> None:
    """Every pose carries the skin's 86 mm span; the joints bend the chord.

    The force law multiplies the span by the chord, so the shape must carry
    both.
    """
    assert (
        foil_shape(pose.joint_angles_deg).span_m == SPAN_M
    ), "The span must be the skin's 86 mm whatever the pose"


def test_profile_is_101_points_closed_at_the_trailing_edge() -> None:
    """The profile has 101 points and ends on the trailing edge at (1, 0)."""
    coordinates = foil_shape(_S_SHAPE).coordinates

    assert coordinates.shape == (
        101,
        2,
    ), f"The profile must be 101 (x, y) points, got {coordinates.shape}"
    assert tuple(coordinates[-1]) == (
        1.0,
        0.0,
    ), "The profile must end on the trailing edge at (1, 0)"


@pytest.mark.parametrize(
    "angles",
    [
        [0.0] * 6,
        [0.0] * 8,
        [0.0] * 6 + [math.nan],
        [0.0] * 6 + [math.inf],
        [[0.0] * 7],
    ],
    ids=["six-angles", "eight-angles", "nan", "infinite", "two-dimensional"],
)
def test_angles_other_than_seven_finite_numbers_are_refused(
    angles: list[Any],
) -> None:
    """Anything but seven finite angles raises before any geometry is built."""
    with pytest.raises(ValueError, match="7 finite joint angles"):
        foil_shape(angles)


@pytest.mark.parametrize(
    ("angle", "side"), [(5.0, 1.0), (-5.0, -1.0)], ids=["plus-5", "minus-5"]
)
def test_a_positive_angle_lifts_the_leading_edge(
    angle: float, side: float
) -> None:
    """Every joint at +5 deg puts the leading edge above the trailing edge.

    The profile keeps the foil's tilt, so its leading edge shows which way
    the joints turned: up for positive angles, down for negative ones.
    """
    coordinates = foil_shape([angle] * 7).coordinates
    leading_edge = coordinates[np.argmin(coordinates[:, 0])]

    assert leading_edge[1] * side > 0.1, (
        f"At {angle:+} deg on every joint the leading edge must be "
        f"{'above' if side > 0 else 'below'} the trailing edge, got "
        f"y={leading_edge[1]:.3f}"
    )


# --------------------------------------------------------------------- #
# Link 7's tip
# --------------------------------------------------------------------- #
def test_link_7s_tip_is_straight_ahead_at_the_neutral_pose() -> None:
    """The chain's 101.71 mm, joint 1 to link 7's tip, on the centreline."""
    tip = link_tip_mm([0.0] * 7)

    assert tip == pytest.approx(
        [101.71, 0.0], abs=0.01
    ), f"The neutral tip must be 101.71 mm straight ahead, got {tip}"


@pytest.mark.parametrize(
    ("angle", "side"), [(5.0, -1.0), (-5.0, 1.0)], ids=["plus-5", "minus-5"]
)
def test_link_7s_tip_reaches_38_675_mm_at_the_ceiling(
    angle: float, side: float
) -> None:
    """Every joint at +5 deg drops the tip; at -5 deg it rises as far."""
    tip = link_tip_mm([angle] * 7)

    assert tip[1] == pytest.approx(side * 38.675, abs=0.001), (
        f"At {angle:+} deg on every joint the tip must sit 38.675 mm "
        f"{'below' if side < 0 else 'above'} the centreline, got {tip[1]:.3f}"
    )


def test_a_batch_of_poses_gives_each_poses_tip() -> None:
    """One call over many poses, as an offline search filters a pool."""
    poses = np.random.default_rng(0).uniform(-5.0, 5.0, size=(50, 7))

    tips = link_tip_mm(poses)

    assert tips.shape == (50, 2), f"One tip per pose, got {tips.shape}"
    alone = np.array([link_tip_mm(pose) for pose in poses])
    assert np.allclose(tips, alone), "A batch must match each pose alone"


@pytest.mark.parametrize(
    "angles",
    [[0.0] * 6, [0.0] * 6 + [math.nan], np.zeros((2, 3, 7))],
    ids=["six-angles", "nan", "three-dimensional"],
)
def test_link_7s_tip_refuses_what_is_not_seven_finite_angles(
    angles: Any,
) -> None:
    """One pose of 7, or a batch of them; nothing else."""
    with pytest.raises(ValueError, match="7 finite joint angles"):
        link_tip_mm(angles)

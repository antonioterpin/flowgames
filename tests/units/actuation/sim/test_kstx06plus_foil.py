"""Tests for the KSTX06plus foil geometry: seven joint angles to a shape.

The simulated KSTX06plus turns its joint angles into the foil's shape -- the
chord, the span and 101 profile points at unit chord -- which the water
channel's force law reads. The geometry is a faithful port of the hydrofoil
repository's ``assemble_foil_profile``, so these tests pin it to that
function's own outputs, pose by pose, from
``tests/support/kstx06plus_foil_reference.py``. They then pin what the rest
of the chain relies on: the setup's 125 mm neutral chord, the skin's 86 mm
span, and 101 points closing at the trailing edge. Anything but seven
finite angles is refused.
"""

import math
from typing import Any

import numpy as np
import pytest

from flowgames.actuation.sim.kstx06plus.foil import foil_shape
from tests.support.kstx06plus_foil_reference import (
    POSES,
    SPAN_M,
    ReferencePose,
)

_POSE_NAMES = [pose.name for pose in POSES]
_S_SHAPE = [2.0, 2.0, 2.0, 1.0, -1.0, -2.0, -3.0]


@pytest.mark.parametrize("pose", POSES, ids=_POSE_NAMES)
def test_shape_matches_the_hydrofoil_repo(pose: ReferencePose) -> None:
    """Each reference pose gives the hydrofoil repo's chord and profile."""
    shape = foil_shape(pose.joint_angles_deg)

    assert shape.chord_m == pytest.approx(
        pose.chord_m, abs=1e-12
    ), "The chord must match the hydrofoil repo's for the same pose"
    np.testing.assert_allclose(
        shape.coordinates,
        np.array(pose.coordinates),
        rtol=0.0,
        atol=1e-9,
        err_msg="The profile must match the hydrofoil repo's for the same pose",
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

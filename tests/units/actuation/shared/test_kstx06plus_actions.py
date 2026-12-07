"""Conditional foil actions preserve bounds, clearance and physical poses.

Complete commands map to the target poses both actuators take before wall
correction, and only those the wall leaves alone count as held unchanged.
"""

from itertools import product
from typing import Any

import numpy as np
import pytest

from flowgames.actuation.kstx06plus.actions import (
    JointActionMap,
    held_unchanged,
    offset_target,
    target_poses_deg,
)
from flowgames.actuation.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.kstx06plus.kinematics import link_tip_mm


@pytest.mark.parametrize(
    ("command", "offset", "limit", "expected"),
    [
        (0, 3, 1, 3),
        (5, 3, 1, 4),
        (-5, 3, 1, 2),
        (0.25, 3, 1, 3.25),
        (5, 3, 0, 3),
        (5, 0, 10, 5),
        (5, 9, 10, 10),
        (-5, -9, 10, -10),
    ],
)
def test_offset_clips_displacement_before_adding_pose(
    command: float, offset: float, limit: float, expected: float
) -> None:
    """Keep a fixed origin and enforce the physical travel ceiling."""
    assert (
        offset_target(command, offset, limit) == expected
    ), "Clip displacement, then offset"


@pytest.mark.parametrize("wall", [0.1, 5.0, 25.0, 30.0])
@pytest.mark.parametrize(
    "limits", [[10.0] * 7, [2.0, 4.0, 6.0, 8.0, 10.0, 3.0, 5.0]]
)
def test_every_action_has_a_feasible_target(
    wall: float, limits: list[float]
) -> None:
    """Every corner and sampled interior control maps to a feasible pose."""
    mapper = JointActionMap(
        limits, action_mapping="sequential", wall_limit_mm=wall
    )
    actions = np.vstack(
        [
            list(product([-1.0, 1.0], repeat=7)),
            np.random.default_rng(12).uniform(-1, 1, (200, 7)),
        ]
    )
    poses = np.array([mapper.decode(action) for action in actions])
    assert np.all(
        np.abs(poses) <= np.asarray(limits) + 1e-12
    ), "Respect every joint's configured travel"
    assert np.all(
        np.abs(link_tip_mm(poses)[:, 1]) <= wall
    ), "Every complete action must satisfy tip clearance"
    np.testing.assert_allclose(mapper.decode(np.zeros(7)), 0, atol=1e-12)


def test_later_controls_do_not_change_earlier_joint_choices() -> None:
    """Later controls depend on the earlier joint angles."""
    mapper = JointActionMap(
        [10.0] * 7, action_mapping="sequential", wall_limit_mm=25.0
    )
    first = mapper.decode(np.ones(7))
    changed = mapper.decode([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    assert first[0] == pytest.approx(
        10.0
    ), "Keep the first joint's full configured range"
    np.testing.assert_allclose(first[:3], changed[:3])
    assert not np.allclose(
        first[3:], changed[3:]
    ), "Later controls select their conditional targets"
    assert not np.allclose(
        first / 10.0, first[0] / 10.0
    ), "The controls can choose different fractions of each joint's travel"


@pytest.mark.parametrize("wall", [None, True, 0, -1, np.nan, np.inf])
def test_sequential_mapping_requires_valid_clearance(
    wall: float | None,
) -> None:
    """Reject invalid geometry before mapping commands."""
    with pytest.raises(ValueError, match="wall_limit_mm"):
        JointActionMap(
            [5.0] * 7, action_mapping="sequential", wall_limit_mm=wall
        )


@pytest.mark.parametrize("actions", [[0.0] * 6, [np.nan] * 7, [1.01] * 7])
def test_invalid_controls_are_rejected(actions: list[float]) -> None:
    """A malformed normalized command must not become a device target."""
    mapper = JointActionMap(
        [5.0] * 7, action_mapping="sequential", wall_limit_mm=25.0
    )
    with pytest.raises(ValueError, match="finite action"):
        mapper.decode(actions)


def test_config_requires_a_wall_and_all_joints() -> None:
    """Validate the node option before either backend starts."""
    with pytest.raises(ValueError, match="requires wall_limit_mm"):
        ActuatorConfigKstx06Plus(
            joint_nodes=tuple(range(101, 108)), action_mapping="sequential"
        )
    with pytest.raises(ValueError, match="requires all foil joints"):
        ActuatorConfigKstx06Plus(
            action_mapping="sequential", wall_limit_mm=25.0, joint_nodes=(101,)
        )
    with pytest.raises(ValueError, match="action_mapping"):
        ActuatorConfigKstx06Plus(
            joint_nodes=tuple(range(101, 108)), action_mapping="typo"
        )


# --------------------------------------------------------------------- #
# Poses held unchanged
# --------------------------------------------------------------------- #
# Three exploration trials at a 10 deg range, in deg: the first keeps link
# 7's tip 1.9 mm off the centreline, the others reach 44.5 mm and 40.2 mm
# to either side, past a 35 mm wall.
_INSIDE = (-4.0, 8.0, 0.0, -2.0, 0.0, -6.0, 6.0)
_PAST_ONE_SIDE = (4.0, 10.0, 10.0, -4.0, 4.0, 10.0, 8.0)
_PAST_OTHER_SIDE = (-4.0, -10.0, -8.0, 10.0, -8.0, -10.0, -10.0)


def _foil(**overrides: Any) -> ActuatorConfigKstx06Plus:
    """The complete foil at a 10 deg range, projected into a 35 mm wall."""
    values: dict[str, Any] = {
        "joint_nodes": tuple(range(101, 108)),
        "max_angle_deg": 10.0,
        "wall_limit_mm": 35.0,
        "wall_violation": "project",
    }
    values.update(overrides)
    return ActuatorConfigKstx06Plus(**values)


@pytest.mark.parametrize("correction", ["scale", "project"])
@pytest.mark.parametrize(
    ("pose", "held"),
    [(_INSIDE, True), (_PAST_ONE_SIDE, False), (_PAST_OTHER_SIDE, False)],
    ids=["inside", "past-one-side", "past-other-side"],
)
def test_only_a_pose_inside_the_wall_is_held_unchanged(
    pose: tuple[float, ...], held: bool, correction: str
) -> None:
    """A command whose tip reaches past the wall is corrected, not held."""
    foil = _foil(wall_violation=correction)

    verdict = held_unchanged(foil, np.array([pose]) / 10.0)

    assert verdict.tolist() == [held], (
        "Only a pose inside the wall may be held as commanded, "
        f"got {verdict} for {pose}"
    )


def test_without_a_wall_every_pose_is_held_unchanged() -> None:
    """With no limit there is no correction, even at the box's corners."""
    actions = np.vstack(
        [np.ones(7), -np.ones(7), np.array([_PAST_ONE_SIDE]) / 10.0]
    )

    verdict = held_unchanged(_foil(wall_limit_mm=None), actions)

    assert verdict.all(), f"Nothing corrects a pose without a wall: {verdict}"


@pytest.mark.parametrize(
    ("correction", "held"), [("scale", True), ("project", False)]
)
def test_projection_also_corrects_a_pose_offset_past_a_joints_range(
    correction: str, held: bool
) -> None:
    """Projection also keeps joints in range; scaling only clears the wall.

    Joint 1 at +5 deg plus a 3 deg offset targets 8 deg, past its 5 deg
    range, with link 7's tip about 14 mm across: inside the wall.
    """
    foil = _foil(
        max_angle_deg=5.0,
        offset_deg=(3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        wall_violation=correction,
    )

    verdict = held_unchanged(foil, np.array([[1.0, 0, 0, 0, 0, 0, 0]]))

    assert verdict.tolist() == [held], (
        f"Under {correction}, a joint past its range is "
        f"{'kept' if held else 'corrected'}, got {verdict}"
    )


def test_target_poses_clip_the_displacement_then_add_the_offset() -> None:
    """Each joint's target follows offset_target, as both actuators apply it."""
    foil = _foil(
        offset_deg=(3.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        max_displacement_deg=(1.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0),
    )
    actions = np.array([[0.5, 0.5, -0.4, 0.0, 0.0, 0.0, 1.0]])

    poses = target_poses_deg(foil, actions)

    np.testing.assert_allclose(
        poses,
        [[4.0, 3.0, -4.0, 0.0, 0.0, 0.0, 10.0]],
        err_msg="Clip each displacement to its cap, then add the offset",
    )


def test_target_poses_are_in_geometric_joint_order() -> None:
    """Controls follow joint_nodes; poses follow the foil, joint 1 first."""
    nodes = tuple(range(107, 100, -1))
    actions = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])

    poses = target_poses_deg(_foil(joint_nodes=nodes), actions)

    np.testing.assert_allclose(
        poses,
        actions[:, ::-1] * 10.0,
        err_msg="With the nodes reversed, the last control moves joint 1",
    )


def test_sequential_target_poses_are_inside_the_wall() -> None:
    """Sequential controls decode to poses the wall never corrects."""
    foil = _foil(action_mapping="sequential")
    actions = np.random.default_rng(3).uniform(-1, 1, (200, 7))

    poses = target_poses_deg(foil, actions)

    np.testing.assert_allclose(
        poses,
        [
            JointActionMap(
                [10.0] * 7, action_mapping="sequential", wall_limit_mm=35.0
            ).decode(a)
            for a in actions
        ],
        err_msg="Decode sequential controls as the actuators do",
    )
    assert held_unchanged(foil, actions).all(), "Every sequential pose is held"


@pytest.mark.parametrize(
    "actions",
    [np.zeros((1, 6)), np.full((1, 7), np.nan), np.full((1, 7), 1.01)],
    ids=["six-controls", "nonfinite", "outside-the-box"],
)
def test_malformed_commands_have_no_target_pose(actions: np.ndarray) -> None:
    """A malformed command is refused rather than judged."""
    with pytest.raises(ValueError, match="finite action"):
        target_poses_deg(_foil(), actions)


def test_a_partial_foil_has_no_target_pose() -> None:
    """A pose describes the whole foil, so every joint must be listed."""
    foil = ActuatorConfigKstx06Plus(joint_nodes=(101,), wall_limit_mm=None)

    with pytest.raises(ValueError, match="every foil joint"):
        target_poses_deg(foil, np.zeros((1, 7)))

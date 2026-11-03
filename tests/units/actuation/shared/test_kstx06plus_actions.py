"""Conditional foil actions preserve bounds, clearance and physical poses."""

from itertools import product

import numpy as np
import pytest

from flowgames.actuation.hw.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.shared.kstx06plus import link_tip_mm
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap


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
    for pose in poses:
        np.testing.assert_allclose(
            mapper.decode(mapper.encode(pose)), pose, atol=1e-8
        )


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


def test_inverse_mapping_preserves_feasible_physical_poses() -> None:
    """Search and replay can still request feasible physical poses."""
    mapper = JointActionMap(
        [10.0] * 7, action_mapping="sequential", wall_limit_mm=25.0
    )
    candidates = np.random.default_rng(23).uniform(-10, 10, (500, 7))
    valid = candidates[np.abs(link_tip_mm(candidates)[:, 1]) <= 25.0]
    assert len(valid) > 300, "Exercise varied feasible physical poses"
    for pose in valid:
        action = mapper.encode(pose).astype(np.float32)
        assert np.all(np.abs(action) <= 1), "Encoded actions stay normalized"
        np.testing.assert_allclose(mapper.decode(action), pose, atol=2e-6)
    with pytest.raises(ValueError, match="wall_limit_mm"):
        mapper.encode([10.0] * 7)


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

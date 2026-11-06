"""Conditional foil actions preserve bounds, clearance and physical poses."""

from itertools import product
from typing import Any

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


@pytest.mark.parametrize("radius", [0.5, [1.0, 0.0, 0.5, 2.0, 0.1, 0.2, 0.3]])
def test_centered_controls_are_absolute_offsets_clipped_to_joint_travel(
    radius: float | list[float],
) -> None:
    """Zero holds the center; repeated controls never accumulate motion."""
    center = np.array([4.8, -3.0, 1.0, 0.0, -4.9, 0.0, 2.0])
    mapper = JointActionMap(
        [5.0] * 7,
        action_mapping="centered",
        action_center_deg=center,
        action_radius_deg=radius,
    )
    np.testing.assert_array_equal(mapper.decode(np.zeros(7)), center)
    for action in (np.ones(7), -np.ones(7), np.linspace(-1, 1, 7)):
        expected = np.clip(center + np.asarray(radius) * action, -5, 5)
        np.testing.assert_allclose(mapper.decode(action), expected)
        np.testing.assert_allclose(mapper.decode(action), expected)
    np.testing.assert_array_equal(mapper.decode(np.zeros(7)), center)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"action_center_deg": None}, "action_center_deg"),
        ({"action_center_deg": [0] * 6}, "action_center_deg"),
        ({"action_center_deg": [np.nan] * 7}, "action_center_deg"),
        ({"action_center_deg": [True] * 7}, "action_center_deg"),
        ({"action_center_deg": [6.0] * 7}, "max_angle_deg"),
        (
            {"action_center_deg": [5.0] * 7, "wall_limit_mm": 0.1},
            "wall_limit_mm",
        ),
        ({"action_radius_deg": None}, "action_radius_deg"),
        ({"action_radius_deg": -1}, "action_radius_deg"),
        ({"action_radius_deg": True}, "action_radius_deg"),
        ({"action_radius_deg": [1] * 6}, "action_radius_deg"),
        ({"action_radius_deg": [np.inf] * 7}, "action_radius_deg"),
        ({"joint_nodes": (101,)}, "all foil joints"),
        ({"action_mapping": "independent"}, "require centered"),
    ],
)
def test_centered_mapping_is_validated_before_startup(
    overrides: dict[str, Any], match: str
) -> None:
    """Invalid poses or ranges must fail before opening the actuator."""
    config = {
        "joint_nodes": tuple(range(101, 108)),
        "action_mapping": "centered",
        "action_center_deg": [0.0] * 7,
        "action_radius_deg": 1.0,
        **overrides,
    }
    with pytest.raises(ValueError, match=match):
        ActuatorConfigKstx06Plus.from_config(config)

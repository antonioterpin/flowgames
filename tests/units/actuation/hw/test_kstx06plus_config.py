"""KSTX06plus config validation tests: required fields, coercion, limits.

The config decides which CAN nodes receive setpoints, which way each joint
turns, how far it may move and how fast, so these tests pin that the joint
nodes and direction signs must be given explicitly (an omission once
flipped half the joints silently), that YAML lists and strings load, that
every angle, velocity and acceleration limit stays under its hard ceiling,
and that every malformed value is refused before any frame can be sent.
"""

import math
from typing import Any

import pytest

from flowgames.actuation.hw.kstx06plus.config import (
    JOINT_ACCELERATION_LIMIT_DEG_S2,
    JOINT_ANGLE_LIMIT_DEG,
    JOINT_VELOCITY_LIMIT_DEG_S,
    ActuatorConfigKstx06Plus,
)
from flowgames.can import CanBitrate

NODES = (101, 102, 103, 104, 105, 106, 107)
SIGNS = (-1, 1, -1, 1, -1, 1, -1)

# Each per-joint limit, with the hard ceiling no config may raise it past.
JOINT_LIMITS = [
    ("max_angle_deg", JOINT_ANGLE_LIMIT_DEG),
    ("max_velocity_deg_s", JOINT_VELOCITY_LIMIT_DEG_S),
    ("max_acceleration_deg_s2", JOINT_ACCELERATION_LIMIT_DEG_S2),
]


def _config(**overrides: Any) -> ActuatorConfigKstx06Plus:
    """A valid seven-joint config, with per-test overrides."""
    values: dict[str, Any] = {
        "name": "foil",
        "actuator_model": "KSTX06plus",
        "joint_nodes": NODES,
        "joint_signs": SIGNS,
    }
    values.update(overrides)
    return ActuatorConfigKstx06Plus(**values)


def test_config_defaults_to_position_mode() -> None:
    """A config that names no mode is in position mode, the only one."""
    assert (
        _config().actuation_mode == "position"
    ), "The joints are position-controlled, so that must be the default"


@pytest.mark.parametrize(
    ("field", "match"),
    [
        ("joint_nodes", "joint_nodes is required"),
        ("joint_signs", "joint_signs is required"),
    ],
)
def test_config_requires_nodes_and_signs(field: str, match: str) -> None:
    """Nodes and signs have no default: a missing one raises loudly.

    A silent default would command nodes that may not exist, or turn half
    the joints the wrong way, without any error.
    """
    with pytest.raises(ValueError, match=match):
        _config(**{field: None})


def test_config_yaml_lists_are_coerced_to_tuples() -> None:
    """YAML loads sequences as lists; the frozen config stores tuples."""
    config = _config(
        joint_nodes=[101, 102],
        joint_signs=[-1, 1],
        max_angle_deg=[5, 3],
        max_velocity_deg_s=[30, 20],
        max_acceleration_deg_s2=[40, 10],
    )
    assert config.joint_nodes == (101, 102), "Nodes must load from a list"
    assert config.joint_signs == (-1, 1), "Signs must load from a list"
    assert config.max_angle_deg == (
        5.0,
        3.0,
    ), "Per-joint angle limits must load from a list, as floats"
    assert config.max_velocity_deg_s == (
        30.0,
        20.0,
    ), "Per-joint velocity limits must load from a list, as floats"
    assert config.max_acceleration_deg_s2 == (
        40.0,
        10.0,
    ), "Per-joint acceleration limits must load from a list, as floats"


def test_config_bitrate_coerced_from_string() -> None:
    """A YAML bitrate string becomes its CanBitrate member."""
    assert (
        _config(bitrate="500K").bitrate is CanBitrate.RATE_500K
    ), "A string bitrate must resolve to the shared CanBitrate enum"


@pytest.mark.parametrize(("field", "ceiling"), JOINT_LIMITS)
def test_config_scalar_limit_broadcasts_to_every_joint(
    field: str, ceiling: float
) -> None:
    """One number for a limit applies the same limit to each joint."""
    limit = ceiling / 2
    assert (
        getattr(_config(**{field: limit}), field) == (limit,) * 7
    ), f"A scalar {field} must cover every configured joint"


@pytest.mark.parametrize(("field", "ceiling"), JOINT_LIMITS)
def test_config_limits_default_to_their_ceilings(
    field: str, ceiling: float
) -> None:
    """A config that sets no limit gives every joint the ceiling."""
    assert (
        getattr(_config(), field) == (ceiling,) * 7
    ), f"An unset {field} must default to its ceiling on every joint"


def test_joint_travel_ceiling_is_five_degrees() -> None:
    """The hard ceiling on joint travel is +/-5 deg."""
    assert JOINT_ANGLE_LIMIT_DEG == 5.0, (
        "The travel ceiling is a safety limit; changing it must be a "
        "deliberate edit of this test"
    )


def test_joint_dynamic_ceilings_are_the_hydrofoil_script_limits() -> None:
    """The velocity and acceleration ceilings are 0.6 rad/s, 0.8 rad/s^2.

    These are the hydrofoil scripts' limits, in degrees, until the servos'
    own limits are measured.
    """
    assert JOINT_VELOCITY_LIMIT_DEG_S == pytest.approx(math.degrees(0.6)), (
        "The velocity ceiling is a safety limit; changing it must be a "
        "deliberate edit of this test"
    )
    assert JOINT_ACCELERATION_LIMIT_DEG_S2 == pytest.approx(
        math.degrees(0.8)
    ), (
        "The acceleration ceiling is a safety limit; changing it must be a "
        "deliberate edit of this test"
    )


@pytest.mark.parametrize(("field", "ceiling"), JOINT_LIMITS)
def test_limits_may_narrow_but_not_widen_the_ceiling(
    field: str, ceiling: float
) -> None:
    """Each joint may have its own limit, at or below the ceiling."""
    limits = tuple(ceiling * f for f in (1.0, 1.0, 0.8, 0.6, 0.6, 0.4, 0.4))
    assert (
        getattr(_config(**{field: limits}), field) == limits
    ), f"Per-joint {field} values at or below the ceiling must be accepted"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"actuation_mode": "speed"}, "only supports 'position'"),
        ({"actuation_mode": "current"}, "only supports 'position'"),
        ({"channel": -1}, "channel must be a non-negative integer"),
        ({"bitrate": "2M"}, "Unsupported bitrate"),
        ({"joint_nodes": ()}, "joint_nodes must not be empty"),
        ({"joint_nodes": (101, 101)}, "joint_nodes must be unique"),
        ({"joint_nodes": (256,)}, r"integer in 0\.\.255"),
        ({"joint_nodes": (-1,)}, r"integer in 0\.\.255"),
        ({"joint_signs": (-1, 1)}, "one entry per joint node"),
        ({"joint_signs": (1, 1, 1, 0, 1, 1, 1)}, r"must be \+1 or -1"),
        ({"joint_signs": (1, 1, 1, 2, 1, 1, 1)}, r"must be \+1 or -1"),
        ({"max_angle_deg": 0.0}, "max_angle_deg must be a positive"),
        ({"max_angle_deg": -1.0}, "max_angle_deg must be a positive"),
        ({"max_angle_deg": math.nan}, "max_angle_deg must be a positive"),
        ({"max_angle_deg": 5.5}, "must not exceed the joint travel limit"),
        (
            {"max_angle_deg": (5.0,) * 6 + (6.0,)},
            "must not exceed the joint travel limit",
        ),
        ({"max_angle_deg": (5.0, 5.0)}, "one entry per joint node"),
        (
            {"max_velocity_deg_s": 0.0},
            "max_velocity_deg_s must be a positive",
        ),
        (
            {"max_velocity_deg_s": math.nan},
            "max_velocity_deg_s must be a positive",
        ),
        (
            {"max_velocity_deg_s": JOINT_VELOCITY_LIMIT_DEG_S + 1},
            "must not exceed the joint velocity limit",
        ),
        (
            {
                "max_velocity_deg_s": (10.0,) * 6
                + (JOINT_VELOCITY_LIMIT_DEG_S + 1,)
            },
            "must not exceed the joint velocity limit",
        ),
        ({"max_velocity_deg_s": (10.0, 10.0)}, "one entry per joint node"),
        (
            {"max_acceleration_deg_s2": -1.0},
            "max_acceleration_deg_s2 must be a positive",
        ),
        (
            {"max_acceleration_deg_s2": math.inf},
            "max_acceleration_deg_s2 must be a positive",
        ),
        (
            {"max_acceleration_deg_s2": JOINT_ACCELERATION_LIMIT_DEG_S2 + 1},
            "must not exceed the joint acceleration limit",
        ),
        (
            {
                "max_acceleration_deg_s2": (10.0,) * 6
                + (JOINT_ACCELERATION_LIMIT_DEG_S2 + 1,)
            },
            "must not exceed the joint acceleration limit",
        ),
        ({"max_acceleration_deg_s2": (10.0,)}, "one entry per joint node"),
        (
            {"feedback_stale_after_s": 0.0},
            "feedback_stale_after_s must be a positive",
        ),
        ({"wait_timeout_s": 0.0}, "wait_timeout_s must be a positive"),
        (
            {"position_tolerance_deg": 0.0},
            "position_tolerance_deg must be a positive",
        ),
        ({"startup_timeout_s": -1.0}, "startup_timeout_s must be a positive"),
    ],
    ids=[
        "speed-mode",
        "current-mode",
        "negative-channel",
        "unknown-bitrate",
        "no-nodes",
        "duplicate-node",
        "node-too-large",
        "negative-node",
        "signs-wrong-length",
        "zero-sign",
        "two-sign",
        "zero-angle",
        "negative-angle",
        "nan-angle",
        "angle-above-ceiling",
        "one-joint-above-ceiling",
        "angles-wrong-length",
        "zero-velocity",
        "nan-velocity",
        "velocity-above-ceiling",
        "one-joint-velocity-above-ceiling",
        "velocities-wrong-length",
        "negative-acceleration",
        "infinite-acceleration",
        "acceleration-above-ceiling",
        "one-joint-acceleration-above-ceiling",
        "accelerations-wrong-length",
        "zero-stale-timeout",
        "zero-wait-timeout",
        "zero-tolerance",
        "negative-startup-timeout",
    ],
)
def test_config_rejects_unsafe_or_malformed_values(
    overrides: dict[str, Any], match: str
) -> None:
    """Values that could address the wrong node or move unsafely fail."""
    with pytest.raises(ValueError, match=match):
        _config(**overrides)

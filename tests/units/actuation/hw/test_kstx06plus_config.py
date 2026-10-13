"""KSTX06plus config validation tests: required fields, coercion, limits.

The config decides which CAN nodes receive setpoints, which way each joint
turns, and how far it may move, so these tests pin that the joint nodes and
direction signs must be given explicitly (an omission once flipped half the
joints silently), that YAML lists and strings load, that every angle limit
stays under the hard travel ceiling, and that every malformed value is
refused before any frame can be sent.
"""

import math
from typing import Any

import pytest

from flowgames.actuation.hw.kstx06plus.config import (
    JOINT_ANGLE_LIMIT_DEG,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.hw.myactuator.protocol import CanBitrate

NODES = (101, 102, 103, 104, 105, 106, 107)
SIGNS = (-1, 1, -1, 1, -1, 1, -1)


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
    )
    assert config.joint_nodes == (101, 102), "Nodes must load from a list"
    assert config.joint_signs == (-1, 1), "Signs must load from a list"
    assert config.max_angle_deg == (
        5.0,
        3.0,
    ), "Per-joint angle limits must load from a list, as floats"


def test_config_bitrate_coerced_from_string() -> None:
    """A YAML bitrate string becomes its CanBitrate member."""
    assert (
        _config(bitrate="500K").bitrate is CanBitrate.RATE_500K
    ), "A string bitrate must resolve to the shared CanBitrate enum"


def test_config_scalar_angle_limit_broadcasts_to_every_joint() -> None:
    """One max_angle_deg number applies the same limit to each joint."""
    assert (
        _config(max_angle_deg=3.0).max_angle_deg == (3.0,) * 7
    ), "A scalar angle limit must cover every configured joint"


def test_joint_travel_ceiling_is_five_degrees() -> None:
    """The hard ceiling on joint travel is +/-5 deg."""
    assert JOINT_ANGLE_LIMIT_DEG == 5.0, (
        "The travel ceiling is a safety limit; changing it must be a "
        "deliberate edit of this test"
    )


def test_angle_limits_may_narrow_but_not_widen_the_ceiling() -> None:
    """Each joint may have its own limit, at or below the ceiling."""
    limits = (5.0, 5.0, 4.0, 3.0, 3.0, 2.0, 2.0)
    assert (
        _config(max_angle_deg=limits).max_angle_deg == limits
    ), "Per-joint limits at or below the ceiling must be accepted"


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

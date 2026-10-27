"""KSTX06plus configuration validation.

Cover joint addresses and signs, per-joint limits, YAML coercion, clearance,
over-current policy and trip limits. Invalid settings fail before startup.
"""

import math
from typing import Any

import pytest

from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    JOINT_ACCELERATION_LIMIT_DEG_S2,
    JOINT_ANGLE_DEFAULT_DEG,
    JOINT_ANGLE_LIMIT_DEG,
    JOINT_MOUNTING_SIGNS,
    JOINT_VELOCITY_LIMIT_DEG_S,
    WALL_BYPASS_DEG,
    WALL_LIMIT_CEILING_MM,
    ActuatorConfigKstx06Plus,
)
from flowgames.can import CanBitrate

NODES = (101, 102, 103, 104, 105, 106, 107)
SIGNS = (1, -1, 1, -1, 1, -1, 1)

# Each per-joint limit, with the hard ceiling no config may raise it past.
JOINT_LIMITS = [
    ("max_angle_deg", JOINT_ANGLE_LIMIT_DEG),
    ("max_velocity_deg_s", JOINT_VELOCITY_LIMIT_DEG_S),
    ("max_acceleration_deg_s2", JOINT_ACCELERATION_LIMIT_DEG_S2),
]

# Each per-joint limit, with what a config that sets none gets: travel has a
# default inside its ceiling, speed and acceleration their ceilings.
JOINT_LIMIT_DEFAULTS = [
    ("max_angle_deg", JOINT_ANGLE_DEFAULT_DEG),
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


@pytest.mark.parametrize("limit", [0.0, -1.0, math.inf, math.nan, True])
def test_tip_limit_rejects_invalid_values(limit: float) -> None:
    """A configured clearance must be positive and finite."""
    with pytest.raises(ValueError, match="wall_limit_mm"):
        _config(wall_limit_mm=limit)


def test_tip_limit_requires_a_complete_foil() -> None:
    """Unknown joint angles cannot be used to validate a complete pose."""
    with pytest.raises(ValueError, match="all foil joints"):
        _config(joint_nodes=(101,), joint_signs=None, wall_limit_mm=25.0)
    assert _config(wall_limit_mm=None).wall_limit_mm is None, "Optional limit"


def test_config_defaults_to_position_mode() -> None:
    """A config that names no mode is in position mode, the only one."""
    assert (
        _config().actuation_mode == "position"
    ), "The joints are position-controlled, so that must be the default"


def test_config_requires_its_nodes() -> None:
    """The nodes have no default: a missing list raises loudly.

    A silent default would command nodes that may not exist.
    """
    with pytest.raises(ValueError, match="joint_nodes is required"):
        _config(joint_nodes=None)


def test_the_foils_joints_and_their_mounting_are_fixed() -> None:
    """Joint N is node 100+N; odd joints are +1, even joints -1.

    Chosen at the setup on 2026-10-18; the simulated twin shares this
    config, so it gets the same table.
    """
    assert FOIL_JOINT_NODES == tuple(range(101, 108)), FOIL_JOINT_NODES
    assert JOINT_MOUNTING_SIGNS == (
        1,
        -1,
        1,
        -1,
        1,
        -1,
        1,
    ), JOINT_MOUNTING_SIGNS


@pytest.mark.parametrize(
    ("nodes", "signs"),
    [
        (NODES, (1, -1, 1, -1, 1, -1, 1)),
        ((102, 103), (-1, 1)),
        ((103, 101, 102), (1, 1, -1)),
    ],
    ids=["the-foil", "a-subset", "any-order"],
)
def test_signs_default_to_how_each_joint_is_mounted(
    nodes: tuple[int, ...], signs: tuple[int, ...]
) -> None:
    """A run need not set joint_signs, and then cannot set them wrong.

    Each node's sign is its joint's, whatever subset or order is listed:
    joint 2 then 3 is -1 then +1, not the table's first two.
    """
    config = _config(joint_nodes=nodes, joint_signs=None)

    assert (
        config.joint_signs == signs
    ), f"Nodes {nodes} must get {signs}, got {config.joint_signs}"


@pytest.mark.parametrize(
    ("signs", "node"),
    [
        ((-1, 1, -1, 1, -1, 1, -1), 101),
        ((1, -1, 1, 1, 1, -1, 1), 104),
        ((1,) * 7, 102),
    ],
    ids=["odd-joints-inverted", "one-joint-flipped", "all-positive"],
)
def test_signs_unlike_the_foils_mounting_are_refused(
    signs: tuple[int, ...], node: int
) -> None:
    """A wrong sign mirrors its joint without any error: refused, named.

    The driver applies a sign to the command and to the feedback alike,
    so the feedback would look right while the joint turned the wrong way.
    """
    with pytest.raises(ValueError, match=rf"joint node {node}"):
        _config(joint_signs=signs)


def test_a_node_that_is_not_one_of_the_foils_joints_is_refused() -> None:
    """Its sign would be unknown: the foil's joints are nodes 101 to 107."""
    with pytest.raises(ValueError, match="joint node 110"):
        _config(joint_nodes=(101, 110), joint_signs=None)


def test_config_yaml_lists_are_coerced_to_tuples() -> None:
    """YAML loads sequences as lists; the frozen config stores tuples."""
    config = _config(
        joint_nodes=[101, 102],
        joint_signs=[1, -1],
        max_angle_deg=[5, 3],
        max_velocity_deg_s=[30, 20],
        max_acceleration_deg_s2=[40, 10],
    )
    assert config.joint_nodes == (101, 102), "Nodes must load from a list"
    assert config.joint_signs == (1, -1), "Signs must load from a list"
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


@pytest.mark.parametrize(("field", "default"), JOINT_LIMIT_DEFAULTS)
def test_config_limits_default_to_their_defaults(
    field: str, default: float
) -> None:
    """A config that sets no limit gives every joint the limit's default.

    Travel defaults to 5 deg, inside its ceiling, so a joint goes further
    only when a config asks; speed and acceleration default to their
    ceilings.
    """
    assert (
        getattr(_config(), field) == (default,) * 7
    ), f"An unset {field} must default to {default} on every joint"


def test_joint_travel_ceiling_is_ten_degrees_and_its_default_five() -> None:
    """The hard ceiling on joint travel is +/-10 deg; the default +/-5 deg."""
    assert JOINT_ANGLE_LIMIT_DEG == 10.0, (
        "The travel ceiling is a safety limit; changing it must be a "
        "deliberate edit of this test"
    )
    assert JOINT_ANGLE_DEFAULT_DEG == 5.0, (
        "The default travel is what every run gets unless it asks for more; "
        "changing it must be a deliberate edit of this test"
    )


def test_travel_may_widen_from_its_default_up_to_the_ceiling() -> None:
    """A config may give the joints any travel up to 10 deg, 10 included."""
    assert (
        _config(max_angle_deg=10.0).max_angle_deg == (10.0,) * 7
    ), "A scalar travel at the ceiling must be accepted for every joint"
    assert (
        _config(max_angle_deg=(10.0,) + (7.5,) * 6).max_angle_deg
        == (10.0,) + (7.5,) * 6
    ), "Per-joint travel above the default must be accepted"


def test_joint_dynamic_ceilings_are_0_6_rad_s_and_0_8_rad_s2() -> None:
    """The velocity and acceleration ceilings are 0.6 rad/s, 0.8 rad/s^2.

    In degrees, until the servos' own limits are measured.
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
        ({"max_angle_deg": 10.5}, "must not exceed the joint travel limit"),
        (
            {"max_angle_deg": (5.0,) * 6 + (10.5,)},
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
        ({"on_overcurrent": "ignore"}, "on_overcurrent must be 'stop' or"),
        ({"max_overcurrent_trips": 0}, "max_overcurrent_trips must be an"),
        ({"max_overcurrent_trips": True}, "max_overcurrent_trips must be an"),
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
        "unknown-overcurrent-routine",
        "zero-trips",
        "boolean-trips",
    ],
)
def test_config_rejects_unsafe_or_malformed_values(
    overrides: dict[str, Any], match: str
) -> None:
    """Values that could address the wrong node or move unsafely fail."""
    with pytest.raises(ValueError, match=match):
        _config(**overrides)


def test_an_over_current_trip_stops_the_run_unless_told_to_carry_on() -> None:
    """Stop by default; continue allows each joint 3 trips per run."""
    config = _config()

    assert (
        config.on_overcurrent,
        config.max_overcurrent_trips,
    ) == ("stop", 3), f"Unexpected defaults {config}"
    carrying_on = _config(on_overcurrent="continue", max_overcurrent_trips=5)
    assert (
        carrying_on.on_overcurrent,
        carrying_on.max_overcurrent_trips,
    ) == ("continue", 5), f"continue must load as given, got {carrying_on}"


# --------------------------------------------------------------------- #
# The soft wall
# --------------------------------------------------------------------- #
def test_the_soft_wall_is_25_mm_by_default_and_at_most_38() -> None:
    """25 mm, a margin below the ~38 mm where the tail blocks the channel."""
    assert _config().wall_limit_mm == 25.0, "The soft wall defaults to 25 mm"
    assert WALL_LIMIT_CEILING_MM == 38.0, (
        "The wall's ceiling is the blockage; changing it must be a "
        "deliberate edit of this test"
    )
    assert (
        _config(wall_limit_mm=38.0).wall_limit_mm == 38.0
    ), "A wall at the ceiling must be accepted"


@pytest.mark.parametrize(
    ("max_angle_deg", "active"),
    [
        (5.0, False),
        (2.5, False),
        (10.0, True),
        ((5.0,) * 6 + (7.5,), True),
    ],
    ids=["the-default-5-deg", "narrower", "10-deg", "one-joint-wider"],
)
def test_the_wall_acts_only_on_a_box_wider_than_5_deg(
    max_angle_deg: float | tuple[float, ...], active: bool
) -> None:
    """At 5 deg or less every pose is sent as asked; wider, the wall acts.

    The box is the widest joint's travel.
    """
    assert WALL_BYPASS_DEG == 5.0, "The bypass is for boxes of 5 deg or less"
    config = _config(max_angle_deg=max_angle_deg)

    assert (
        config.wall_active is active
    ), f"A box of {max_angle_deg} deg must have the wall active={active}"


@pytest.mark.parametrize(
    ("wall", "match"),
    [
        (0.0, "wall_limit_mm must be a positive"),
        (-25.0, "wall_limit_mm must be a positive"),
        (math.nan, "wall_limit_mm must be a positive"),
        (True, "wall_limit_mm must be a positive"),
        (38.5, "wall_limit_mm must not exceed"),
    ],
    ids=["zero", "negative", "nan", "boolean", "past-the-blockage"],
)
def test_a_wall_that_is_not_a_length_or_past_38_mm_is_refused(
    wall: float, match: str
) -> None:
    """The wall must be a positive length, at most the blockage's 38 mm."""
    with pytest.raises(ValueError, match=match):
        _config(wall_limit_mm=wall)


def test_an_active_wall_needs_all_seven_joints() -> None:
    """Link 7's tip depends on every joint, so a subset cannot be walled.

    With the wall inactive, a subset is still fine.
    """
    with pytest.raises(ValueError, match="all seven of the foil's joints"):
        _config(joint_nodes=(101, 102), joint_signs=None, max_angle_deg=10.0)
    subset = _config(joint_nodes=(101, 102), joint_signs=None)
    assert not subset.wall_active, "A 5 deg subset has no wall to apply"

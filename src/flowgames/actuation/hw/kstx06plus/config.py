"""Configuration for the KSTX06plus joint actuator."""

from __future__ import annotations

import math
from dataclasses import dataclass

from flowgames.actuation.actuator import ActuationMode, ActuatorConfig
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap
from flowgames.can import CanBitrate
from flowgames.validation import is_number

# Hard ceiling on every joint's travel, in degrees. It is a module constant
# rather than a field so that no config file can raise it: max_angle_deg may
# set a joint's travel up to this but never past it. It sits inside the
# firmware's own clamp (+/-12 deg by default).
JOINT_ANGLE_LIMIT_DEG = 10.0

# Every joint's travel unless a config asks for more, up to the ceiling: by
# default, a normalized command of +/-1 targets +/-5 deg.
JOINT_ANGLE_DEFAULT_DEG = 5.0

# Maximum configurable lateral tip displacement, in mm.
WALL_LIMIT_CEILING_MM = 38.0

# Hard ceilings on how fast every joint's setpoint may move (deg/s) and
# change speed (deg/s^2), bound by the same rule: max_velocity_deg_s and
# max_acceleration_deg_s2 may narrow them but never widen them. Until the
# servos' own limits are measured, they are 0.6 rad/s and 0.8 rad/s^2,
# which are also the defaults.
JOINT_VELOCITY_LIMIT_DEG_S = math.degrees(0.6)
JOINT_ACCELERATION_LIMIT_DEG_S2 = math.degrees(0.8)

# The foil's joints, joint 1 first: joint N is node 100+N.
FOIL_JOINT_NODES: tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107)

# How each joint is mounted, joint 1 first: its angle in the foil's frame is
# sign * the servo's own angle. Odd joints turn positive their own way, even
# joints the other, as chosen at the setup on 2026-10-18. Every config uses
# it, as its default and its only accepted signs: a wrong sign mirrors its
# joint without any error, since the driver applies it to command and
# feedback alike.
JOINT_MOUNTING_SIGNS: tuple[int, ...] = (1, -1, 1, -1, 1, -1, 1)

_MAX_NODE = 0xFF


def _require_positive_finite(value: object, name: str) -> None:
    """Raises unless ``value`` is a positive finite number.

    Args:
        value: Value to check.
        name: Field name, for the error message.

    Raises:
        ValueError: If ``value`` is not a positive finite number.
    """
    if not is_number(value) or value <= 0:
        raise ValueError(
            f"{name} must be a positive finite number, got {value}."
        )


def _coerce_bitrate(config: ActuatorConfigKstx06Plus) -> None:
    """Resolves a YAML bitrate string to its ``CanBitrate`` member.

    Args:
        config: Configuration whose bitrate is normalized in place.

    Raises:
        ValueError: If the bitrate is not a supported ``CanBitrate`` value.
    """
    if isinstance(config.bitrate, CanBitrate):
        return
    try:
        object.__setattr__(config, "bitrate", CanBitrate(config.bitrate))
    except ValueError as error:
        valid = [bitrate.value for bitrate in CanBitrate]
        raise ValueError(
            f"Unsupported bitrate {config.bitrate!r}. Valid values: {valid}"
        ) from error


def _coerce_joint_nodes(config: ActuatorConfigKstx06Plus) -> tuple[int, ...]:
    """Validates the joint node addresses and stores them as a tuple.

    Args:
        config: Configuration whose nodes are normalized in place.

    Returns:
        The validated node addresses, in joint order.

    Raises:
        ValueError: If the nodes are missing, empty, duplicated, or not
            integers in 0..255.
    """
    if config.joint_nodes is None:
        raise ValueError(
            "joint_nodes is required for KSTX06plus and was not set. It is"
            " normally injected by the experiment from its joint preset."
        )
    nodes = tuple(config.joint_nodes)
    if not nodes:
        raise ValueError("joint_nodes must not be empty.")
    for node in nodes:
        if (
            isinstance(node, bool)
            or not isinstance(node, int)
            or not 0 <= node <= _MAX_NODE
        ):
            raise ValueError(
                f"Each joint node must be an integer in 0..255, got {node!r}."
            )
    if len(set(nodes)) != len(nodes):
        raise ValueError(f"joint_nodes must be unique, got {nodes}.")
    object.__setattr__(config, "joint_nodes", nodes)
    return nodes


def _coerce_joint_signs(
    config: ActuatorConfigKstx06Plus, nodes: tuple[int, ...]
) -> None:
    """Gives each joint its mounting sign, or checks the signs given match.

    Each node's sign is its joint's, from ``JOINT_MOUNTING_SIGNS``, whatever
    subset and order of the foil's joints the config lists.

    Args:
        config: Configuration whose signs are set or normalized in place.
        nodes: The configured joint nodes, already validated.

    Raises:
        ValueError: If a node is not one of the foil's joints, or the signs
            given are the wrong count, not +1 or -1, or differ from how a
            joint is mounted.
    """
    mounting = dict(zip(FOIL_JOINT_NODES, JOINT_MOUNTING_SIGNS, strict=True))
    for node in nodes:
        if node not in mounting:
            raise ValueError(
                f"joint node {node} is not one of the foil's joints, nodes "
                f"{FOIL_JOINT_NODES[0]} to {FOIL_JOINT_NODES[-1]} (joint N is "
                "node 100+N), so its direction sign is unknown."
            )
    expected = tuple(mounting[node] for node in nodes)
    if config.joint_signs is None:
        object.__setattr__(config, "joint_signs", expected)
        return
    signs = tuple(config.joint_signs)
    if len(signs) != len(nodes):
        raise ValueError(
            "joint_signs must have one entry per joint node"
            f" ({len(nodes)}), got {len(signs)}."
        )
    if any(sign not in (1, -1) for sign in signs):
        raise ValueError(f"Each joint sign must be +1 or -1, got {signs}.")
    for node, sign, mounted in zip(nodes, signs, expected, strict=True):
        if sign != mounted:
            raise ValueError(
                "joint_signs do not match how the foil's joints are mounted: "
                f"joint node {node} has sign {sign:+d}, but it is mounted "
                f"{mounted:+d}. Leave joint_signs out, and each joint gets "
                "its mounting's."
            )
    object.__setattr__(config, "joint_signs", tuple(int(s) for s in signs))


def _coerce_joint_limit(
    config: ActuatorConfigKstx06Plus,
    field: str,
    n_joints: int,
    ceiling: float,
    ceiling_name: str,
) -> None:
    """Broadcasts or normalizes one per-joint limit, then checks it.

    Args:
        config: Configuration whose limit is normalized in place.
        field: Name of the limit's field, such as ``max_angle_deg``.
        n_joints: Number of configured joint nodes.
        ceiling: Hard ceiling no joint's limit may exceed.
        ceiling_name: What the ceiling bounds, with its unit, for the
            error message (e.g. ``"travel limit of 5.0 deg"``).

    Raises:
        ValueError: If the count differs from the joints, or a limit is not
            a positive finite number or exceeds ``ceiling``.
    """
    limits = getattr(config, field)
    if isinstance(limits, (list, tuple)):
        per_joint = tuple(float(limit) for limit in limits)
    else:
        _require_positive_finite(limits, field)
        per_joint = (float(limits),) * n_joints
    if len(per_joint) != n_joints:
        raise ValueError(
            f"{field} must be a scalar or have one entry per joint"
            f" node ({n_joints}), got {len(per_joint)}."
        )
    for limit in per_joint:
        _require_positive_finite(limit, field)
        if limit > ceiling:
            raise ValueError(
                f"{field} must not exceed the joint {ceiling_name},"
                f" got {limit}."
            )
    object.__setattr__(config, field, per_joint)


# Supported responses to an over-current trip.
_OVERCURRENT_ROUTINES = ("stop", "continue")


def _coerce_action_mapping(
    config: ActuatorConfigKstx06Plus, nodes: tuple[int, ...]
) -> None:
    """Validate the mapping and normalize its optional local action box."""
    if config.action_mapping not in ("independent", "sequential", "centered"):
        raise ValueError(
            "action_mapping must be independent, sequential or centered."
        )
    if config.action_mapping == "sequential" and config.wall_limit_mm is None:
        raise ValueError("Sequential action mapping requires wall_limit_mm.")
    if config.action_mapping == "centered":
        if set(nodes) != set(FOIL_JOINT_NODES):
            raise ValueError("Centered mapping requires all foil joints")
        angle_limits = config.max_angle_deg
        assert isinstance(angle_limits, tuple), "Joint limits are normalized"
        mapping = JointActionMap(
            [angle_limits[nodes.index(node)] for node in FOIL_JOINT_NODES],
            action_mapping="centered",
            wall_limit_mm=config.wall_limit_mm,
            action_center_deg=config.action_center_deg,
            action_radius_deg=config.action_radius_deg,
        )
        object.__setattr__(
            config, "action_center_deg", tuple(mapping.center.tolist())
        )
        object.__setattr__(
            config, "action_radius_deg", tuple(mapping.radius.tolist())
        )
    elif (
        config.action_center_deg is not None
        or config.action_radius_deg is not None
    ):
        raise ValueError("Action center and radius require centered mapping")


@dataclass(frozen=True)
class ActuatorConfigKstx06Plus(ActuatorConfig):
    """Configuration for the KSTX06plus position-controlled joints.

    The selected action mapping converts normalized commands to geometric
    joint angles; the driver multiplies by ``joint_signs[i]``
    on the wire, for servos whose axes are mounted the other way round.

    Attributes:
        channel: Kvaser CAN channel index (0-based).
        bitrate: CAN bus bitrate; must match every other node on the bus.
        joint_nodes: CAN node address of each joint, in joint order,
            each one of the foil's (``FOIL_JOINT_NODES``). Required: there
            is no safe default for which nodes to command.
        joint_signs: Direction sign (+1 or -1) of each joint, in joint
            order. Defaults to, and must equal, how each listed joint is
            mounted (``JOINT_MOUNTING_SIGNS``): a wrong sign would mirror
            its joint without any error.
        max_angle_deg: Absolute joint travel limit in degrees; independent
            mapping reaches it at +/-1. A scalar applies to every joint.
            Defaults to
            ``JOINT_ANGLE_DEFAULT_DEG``; each value is capped at
            ``JOINT_ANGLE_LIMIT_DEG``.
        max_velocity_deg_s: Highest speed of each joint's setpoint, in
            deg/s. A scalar is broadcast to every joint. Each value is
            capped at ``JOINT_VELOCITY_LIMIT_DEG_S``.
        max_acceleration_deg_s2: Highest rate at which each joint's
            setpoint may change speed, in deg/s^2. A scalar is broadcast to
            every joint. Each value is capped at
            ``JOINT_ACCELERATION_LIMIT_DEG_S2``.
        feedback_stale_after_s: A joint's feedback is reported as NaN when
            no angle telemetry has arrived for this long.
        wait_timeout_s: Upper bound on a blocking ``apply(wait=True)``.
        position_tolerance_deg: A joint counts as having reached its target
            once its setpoint has landed on the target and its measured
            angle is within this many degrees of it.
        startup_timeout_s: Upper bound on each wait during startup, such as
            for every joint's first telemetry.
        action_mapping: ``independent`` scales each normalized joint action
            by its angle limit. ``sequential`` conditions each joint's range
            on earlier choices and the remaining joints' feasible completions.
            Requires the complete foil and a wall limit. ``centered`` adds
            bounded offsets to a supplied pose and requires the complete foil.
        action_center_deg: Seven geometric angles for centered mapping, in
            joint order 101--107 regardless of command order. Must be feasible.
        action_radius_deg: Maximum offset from the center in degrees, scalar
            or seven values in geometric order. Zero freezes that joint.
        wall_limit_mm: Maximum lateral displacement of the final link tip
            for a target pose, capped at ``WALL_LIMIT_CEILING_MM``. Targets
            beyond the limit use the selected correction method. ``None``
            disables this constraint.
            Requires all foil joints so the full pose can be checked.
        wall_violation: Target correction: uniform ``scale`` or numerical
            Euclidean ``project`` in geometric joint degrees.
        on_overcurrent: What a joint's over-current trip (``_OC_``) does.
            ``"stop"`` latches a fault and starts shutdown. ``"continue"``
            logs and counts the trip while the firmware handles recovery.
        max_overcurrent_trips: Under ``"continue"``, how many trips each
            joint may have in a run; the next one is a fault.
    """

    actuation_mode: ActuationMode = "position"
    channel: int = 0
    bitrate: CanBitrate = CanBitrate.RATE_1M
    joint_nodes: tuple[int, ...] | None = None
    joint_signs: tuple[int, ...] | None = None
    max_angle_deg: tuple[float, ...] | float = JOINT_ANGLE_DEFAULT_DEG
    max_velocity_deg_s: tuple[float, ...] | float = JOINT_VELOCITY_LIMIT_DEG_S
    max_acceleration_deg_s2: tuple[float, ...] | float = (
        JOINT_ACCELERATION_LIMIT_DEG_S2
    )
    feedback_stale_after_s: float = 0.1
    wait_timeout_s: float = 2.0
    position_tolerance_deg: float = 0.25
    startup_timeout_s: float = 2.0
    wall_limit_mm: float | None = None
    action_mapping: str = "independent"
    action_center_deg: tuple[float, ...] | None = None
    action_radius_deg: tuple[float, ...] | float | None = None

    wall_violation: str = "scale"
    on_overcurrent: str = "stop"
    max_overcurrent_trips: int = 3

    def __post_init__(self) -> None:
        """Validates the configuration parameters.

        Raises:
            ValueError: If any parameter is invalid.
        """
        super().__post_init__()
        if self.actuation_mode != "position":
            raise ValueError(
                f"Unsupported actuation mode: {self.actuation_mode}."
                " KSTX06plus only supports 'position' mode."
            )
        if (
            isinstance(self.channel, bool)
            or not isinstance(self.channel, int)
            or self.channel < 0
        ):
            raise ValueError("channel must be a non-negative integer.")
        _coerce_bitrate(self)
        nodes = _coerce_joint_nodes(self)
        _coerce_joint_signs(self, nodes)

        if self.wall_violation not in ("scale", "project"):
            raise ValueError("wall_violation must be 'scale' or 'project'.")
        if self.wall_limit_mm is not None:
            _require_positive_finite(self.wall_limit_mm, "wall_limit_mm")
            if self.wall_limit_mm > WALL_LIMIT_CEILING_MM:
                raise ValueError(
                    "wall_limit_mm must not exceed "
                    f"{WALL_LIMIT_CEILING_MM} mm, got {self.wall_limit_mm}."
                )
            if set(nodes) != set(FOIL_JOINT_NODES):
                raise ValueError(
                    "wall_limit_mm requires all foil joints to validate poses."
                )
        for field, ceiling, ceiling_name in (
            (
                "max_angle_deg",
                JOINT_ANGLE_LIMIT_DEG,
                f"travel limit of {JOINT_ANGLE_LIMIT_DEG} deg",
            ),
            (
                "max_velocity_deg_s",
                JOINT_VELOCITY_LIMIT_DEG_S,
                f"velocity limit of {JOINT_VELOCITY_LIMIT_DEG_S:.2f} deg/s",
            ),
            (
                "max_acceleration_deg_s2",
                JOINT_ACCELERATION_LIMIT_DEG_S2,
                "acceleration limit of"
                f" {JOINT_ACCELERATION_LIMIT_DEG_S2:.2f} deg/s^2",
            ),
        ):
            _coerce_joint_limit(self, field, len(nodes), ceiling, ceiling_name)
        _coerce_action_mapping(self, nodes)
        for name in (
            "feedback_stale_after_s",
            "wait_timeout_s",
            "position_tolerance_deg",
            "startup_timeout_s",
        ):
            _require_positive_finite(getattr(self, name), name)
        if self.on_overcurrent not in _OVERCURRENT_ROUTINES:
            raise ValueError(
                "on_overcurrent must be 'stop' or 'continue', got "
                f"{self.on_overcurrent!r}."
            )
        trips = self.max_overcurrent_trips
        if isinstance(trips, bool) or not isinstance(trips, int) or trips < 1:
            raise ValueError(
                "max_overcurrent_trips must be an integer of at least 1, got "
                f"{trips!r}."
            )

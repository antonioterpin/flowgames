"""Independent and conditional normalized controls for the foil joints.

Complete commands also map to the target poses both actuators take before
wall correction, and to whether the wall would leave those poses alone.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from flowgames.actuation.kstx06plus.config import (
    FOIL_JOINT_NODES,
    JOINT_ANGLE_LIMIT_DEG,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.kstx06plus.kinematics import (
    CHAIN_LENGTH_MM,
    JOINT_FRACTIONS,
    N_JOINTS,
    tip_within_limit,
)

_LENGTHS_MM = np.diff(JOINT_FRACTIONS) * CHAIN_LENGTH_MM
_ANGLE_TOLERANCE = 1e-10


def offset_target(
    angle_deg: float, offset_deg: float, displacement_deg: float
) -> float:
    """Clip displacement, add the offset, and cap physical travel."""
    delta = max(-displacement_deg, min(displacement_deg, angle_deg))
    return max(
        -JOINT_ANGLE_LIMIT_DEG, min(JOINT_ANGLE_LIMIT_DEG, offset_deg + delta)
    )


class JointActionMap:
    """Map normalized controls to physical angles, in geometric joint order.

    Sequential controls span the feasible interval conditional on earlier
    choices. Feasibility means that some completion of the remaining joints
    respects the final-tip wall. With total angular travel below 90 degrees,
    tip displacement is monotone in every joint angle, so the remaining
    joints' two extreme poses determine that interval exactly.
    """

    def __init__(
        self,
        max_angle_deg: Sequence[float] | np.ndarray,
        *,
        action_mapping: str = "independent",
        wall_limit_mm: float | None = None,
    ) -> None:
        """Validate the mapping and precompute the remaining-link geometry."""
        self.limits = np.array(max_angle_deg, dtype=float, copy=True)
        if self.limits.shape != (N_JOINTS,) or not np.all(
            np.isfinite(self.limits) & (self.limits > 0)
        ):
            raise ValueError(
                "Expected positive finite limits for every foil joint"
            )
        if action_mapping not in ("independent", "sequential"):
            raise ValueError(
                "action_mapping must be 'independent' or 'sequential'"
            )
        self.sequential = action_mapping == "sequential"
        self.wall = wall_limit_mm
        if self.sequential:
            self._validate_sequential_geometry()
            self._precompute_remaining_links()

    def _validate_sequential_geometry(self) -> None:
        """Require a positive wall limit and monotone tip displacement."""
        wall_limit_mm = self.wall
        if (
            wall_limit_mm is None
            or isinstance(wall_limit_mm, bool)
            or not np.isfinite(wall_limit_mm)
            or wall_limit_mm <= 0
        ):
            raise ValueError(
                "Sequential action mapping requires a positive finite "
                "wall_limit_mm"
            )
        if self.limits.sum() >= 90:
            raise ValueError(
                "Sequential action mapping requires total joint limits "
                "below 90 degrees"
            )

    def _precompute_remaining_links(self) -> None:
        """Calculate reach and phase for each remaining joint chain."""
        self.radians = np.deg2rad(self.limits)
        self.reach = np.empty(N_JOINTS)
        self.phase = np.empty(N_JOINTS)
        for joint in range(N_JOINTS):
            offsets = np.r_[0.0, np.cumsum(self.radians[joint + 1 :])]
            tail = np.sum(_LENGTHS_MM[joint:] * np.exp(1j * offsets))
            self.reach[joint] = abs(tail)
            self.phase[joint] = np.angle(tail)

    def _interval(
        self, joint: int, heading: float, lateral: float
    ) -> tuple[float, float]:
        """Bound the next angle using the two extreme remaining completions."""
        assert self.wall is not None, "Sequential mapping has a wall limit"
        # Keep interval endpoints inside the wall despite rounding.
        wall = self.wall * (1.0 - 1e-12)
        low = (
            np.arcsin(
                float(np.clip((-wall - lateral) / self.reach[joint], -1, 1))
            )
            - heading
            - self.phase[joint]
        )
        high = (
            np.arcsin(
                float(np.clip((wall - lateral) / self.reach[joint], -1, 1))
            )
            - heading
            + self.phase[joint]
        )
        low = max(-self.radians[joint], low)
        high = min(self.radians[joint], high)
        if low > high + _ANGLE_TOLERANCE:
            raise ValueError(
                "The chosen prefix has no feasible joint completion"
            )
        return float(low), float(max(low, high))

    def decode(self, actions: Sequence[float] | np.ndarray) -> np.ndarray:
        """Convert a complete normalized action into geometric joint degrees."""
        values = np.asarray(actions, dtype=float)
        if (
            values.shape != (N_JOINTS,)
            or not np.all(np.isfinite(values))
            or np.any(np.abs(values) > 1)
        ):
            raise ValueError(
                "Expected one finite action in [-1, 1] per foil joint"
            )
        if not self.sequential:
            return values * self.limits
        angles = np.empty(N_JOINTS)
        heading = lateral = 0.0
        for joint, action in enumerate(values):
            low, high = self._interval(joint, heading, lateral)
            angle = low + (float(action) + 1.0) * 0.5 * (high - low)
            angles[joint] = angle
            heading += angle
            lateral += _LENGTHS_MM[joint] * np.sin(heading)
        return np.rad2deg(angles)


def target_poses_deg(
    config: ActuatorConfigKstx06Plus,
    actions: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Target poses of complete commands, before any wall correction.

    Follows both actuators: each control is mapped by ``action_mapping``,
    then its displacement is clipped and the fixed offset added.

    Args:
        config: The foil's actuator settings, listing every foil joint.
        actions: Complete commands, ``(n, N_JOINTS)``, each control in
            [-1, 1] and in ``joint_nodes`` order.

    Returns:
        Geometric joint degrees, ``(n, N_JOINTS)``, joint 1 first.

    Raises:
        ValueError: If the config does not list every foil joint, or a
            command is not one finite control in [-1, 1] per joint.
    """
    nodes = tuple(config.joint_nodes or ())
    if sorted(nodes) != sorted(FOIL_JOINT_NODES):
        raise ValueError("Target poses need every foil joint in joint_nodes")
    values = np.asarray(actions, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != N_JOINTS
        or not np.all(np.isfinite(values))
        or np.any(np.abs(values) > 1)
    ):
        raise ValueError("Expected one finite action in [-1, 1] per foil joint")
    # Commands follow joint_nodes; the mapping, offsets and wall work in
    # geometric order, joint 1 first.
    order = [nodes.index(node) for node in FOIL_JOINT_NODES]
    limits = np.asarray(config.max_angle_deg, dtype=float)[order]
    offsets = np.asarray(config.offset_deg, dtype=float)[order]
    displacements = np.asarray(config.max_displacement_deg, dtype=float)[order]
    mapper = JointActionMap(
        limits,
        action_mapping=config.action_mapping,
        wall_limit_mm=config.wall_limit_mm,
    )
    angles = np.array(
        [mapper.decode(action) for action in values[:, order]]
    ).reshape(len(values), N_JOINTS)
    return np.vectorize(offset_target, otypes=[float])(
        angles, offsets, displacements
    )


def held_unchanged(
    config: ActuatorConfigKstx06Plus,
    actions: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Whether the foil holds each complete command's pose uncorrected.

    The soft wall corrects a target pose whose link 7 tip passes
    ``wall_limit_mm``; projection also brings every joint within its
    ``max_angle_deg``. A corrected command is held at a pose other than the
    one it names, so its measured forces belong to that other pose.

    Args:
        config: The foil's actuator settings.
        actions: Complete commands, ``(n, N_JOINTS)``, each control in
            [-1, 1] and in ``joint_nodes`` order.

    Returns:
        One boolean per command: True when the wall leaves it alone.

    Raises:
        ValueError: As :func:`target_poses_deg`, when the wall is enabled.
    """
    if config.wall_limit_mm is None:
        return np.ones(len(actions), dtype=bool)
    poses = target_poses_deg(config, actions)
    held = np.asarray(tip_within_limit(poses, config.wall_limit_mm))
    if config.wall_violation == "project":
        # Projection returns a pose unchanged only within both constraints.
        nodes = tuple(config.joint_nodes or ())
        limits = np.asarray(config.max_angle_deg, dtype=float)[
            [nodes.index(node) for node in FOIL_JOINT_NODES]
        ]
        held &= np.all(np.abs(poses) <= limits, axis=1)
    return held

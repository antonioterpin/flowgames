"""Independent and conditional normalized controls for the foil joints."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from flowgames.actuation.shared.kstx06plus import (
    CHAIN_LENGTH_MM,
    JOINT_FRACTIONS,
    N_JOINTS,
)

_LENGTHS_MM = np.diff(JOINT_FRACTIONS) * CHAIN_LENGTH_MM
_ANGLE_TOLERANCE = 1e-10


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
        if not self.sequential:
            return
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

    def encode(
        self, joint_angles_deg: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """Encode the requested physical pose as normalized controls.

        Reject poses outside the configured joint bounds or tip clearance.
        The inverse is also used by search, replay and fixed-pose agents.
        """
        angles = np.asarray(joint_angles_deg, dtype=float)
        if (
            angles.shape != (N_JOINTS,)
            or not np.all(np.isfinite(angles))
            or np.any(np.abs(angles) > self.limits + _ANGLE_TOLERANCE)
        ):
            raise ValueError("Pose exceeds the configured joint angle limits")
        if not self.sequential:
            return np.clip(angles / self.limits, -1, 1)
        actions = np.empty(N_JOINTS)
        heading = lateral = 0.0
        for joint, angle in enumerate(np.deg2rad(angles)):
            low, high = self._interval(joint, heading, lateral)
            if (
                angle < low - _ANGLE_TOLERANCE
                or angle > high + _ANGLE_TOLERANCE
            ):
                raise ValueError("Pose exceeds the configured wall_limit_mm")
            width = high - low
            actions[joint] = (
                0.0
                if width <= _ANGLE_TOLERANCE
                else np.clip(2.0 * (angle - low) / width - 1.0, -1, 1)
            )
            heading += angle
            lateral += _LENGTHS_MM[joint] * np.sin(heading)
        return actions

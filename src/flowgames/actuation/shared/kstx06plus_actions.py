"""Independent, centered and conditional normalized foil controls."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from flowgames.actuation.shared.kstx06plus import (
    CHAIN_LENGTH_MM,
    JOINT_FRACTIONS,
    N_JOINTS,
    link_tip_mm,
)
from flowgames.validation import is_number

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
        action_center_deg: Sequence[float] | np.ndarray | None = None,
        action_radius_deg: Sequence[float] | np.ndarray | float | None = None,
    ) -> None:
        """Validate the mapping and precompute the remaining-link geometry."""
        self.limits = np.array(max_angle_deg, dtype=float, copy=True)
        if self.limits.shape != (N_JOINTS,) or not np.all(
            np.isfinite(self.limits) & (self.limits > 0)
        ):
            raise ValueError(
                "Expected positive finite limits for every foil joint"
            )
        if action_mapping not in ("independent", "sequential", "centered"):
            raise ValueError(
                "action_mapping must be independent, sequential or centered"
            )
        self.sequential = action_mapping == "sequential"
        self.center = np.zeros(N_JOINTS)
        self.radius = self.limits.copy()
        self.lower, self.upper = -self.limits, self.limits
        self.wall = wall_limit_mm
        if action_mapping == "centered":
            self._configure_center(action_center_deg, action_radius_deg)
        elif action_center_deg is not None or action_radius_deg is not None:
            raise ValueError(
                "Action center and radius require centered mapping"
            )
        if self.sequential:
            self._validate_sequential_geometry()
            self._precompute_remaining_links()

    def _configure_center(
        self,
        center: Sequence[float] | np.ndarray | None,
        radius: Sequence[float] | np.ndarray | float | None,
    ) -> None:
        """Require a feasible center and clip its action box to joint travel."""
        values = np.asarray(center, dtype=object)
        if values.shape != (N_JOINTS,) or not all(
            is_number(value) for value in values
        ):
            raise ValueError(
                "action_center_deg needs seven finite joint angles"
            )
        self.center = np.asarray(values, dtype=float).copy()
        if np.any(np.abs(self.center) > self.limits):
            raise ValueError("action_center_deg must respect max_angle_deg")
        if self.wall is not None:
            if not is_number(self.wall) or self.wall <= 0:
                raise ValueError("wall_limit_mm must be positive and finite")
            if abs(float(link_tip_mm(self.center)[1])) > self.wall:
                raise ValueError("action_center_deg must respect wall_limit_mm")
        values = np.asarray(
            [radius] * N_JOINTS if is_number(radius) else radius, dtype=object
        )
        if values.shape != (N_JOINTS,) or not all(
            is_number(value) and value >= 0 for value in values
        ):
            raise ValueError(
                "action_radius_deg needs a nonnegative finite scalar "
                "or seven values"
            )
        self.radius = np.asarray(values, dtype=float).copy()
        self.lower = np.maximum(self.center - self.radius, -self.limits)
        self.upper = np.minimum(self.center + self.radius, self.limits)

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
            return np.clip(
                self.center + values * self.radius, self.lower, self.upper
            )
        angles = np.empty(N_JOINTS)
        heading = lateral = 0.0
        for joint, action in enumerate(values):
            low, high = self._interval(joint, heading, lateral)
            angle = low + (float(action) + 1.0) * 0.5 * (high - low)
            angles[joint] = angle
            heading += angle
            lateral += _LENGTHS_MM[joint] * np.sin(heading)
        return np.rad2deg(angles)

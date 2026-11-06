"""Target-pose clearance handling shared by hardware and simulation.

Scaling preserves offsets from the configured center (neutral by default).
Projection minimizes changes within joint and optional local bounds. Both
methods constrain the final link tip at the target pose. Streamed setpoints
are also scaled to satisfy the clearance limit.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize

from flowgames.actuation.shared import trajectory
from flowgames.actuation.shared.kstx06plus import N_JOINTS, link_tip_mm
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap
from flowgames.logging import log_value, logging_state
from flowgames.validation import is_number

# The scale factor is found to within this, always on the wall's inside.
WALL_SCALE_TOLERANCE = 1e-6
# Leave a small clearance margin so optimizer roundoff cannot cross the limit.
_PROJECTION_MARGIN_MM = 1e-7
_PROJECTION_TOLERANCE = 1e-10
_PROJECTION_MAX_ITERATIONS = 100


def _lateral_tip_mm(pose: np.ndarray) -> float:
    """Return lateral tip displacement in the shared geometric frame."""
    return float(link_tip_mm(pose)[1])


def _validated_pose(
    joint_angles_deg: Sequence[float] | np.ndarray, wall_limit_mm: float
) -> np.ndarray:
    """Copy a finite foil pose and validate the positive clearance limit.

    Raises:
        ValueError: If the pose or clearance limit is invalid.
    """
    pose = np.array(joint_angles_deg, dtype=float)
    if pose.shape != (N_JOINTS,) or not np.all(np.isfinite(pose)):
        raise ValueError(
            f"Expected {N_JOINTS} finite joint angles "
            f"in degrees, got {joint_angles_deg!r}."
        )
    if not is_number(wall_limit_mm) or wall_limit_mm <= 0:
        raise ValueError(
            "wall_limit_mm must be a positive finite length, got "
            f"{wall_limit_mm!r}."
        )
    return pose


def scale_into_wall(
    joint_angles_deg: Sequence[float] | np.ndarray,
    wall_limit_mm: float,
    *,
    center_deg: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Scale toward a feasible center until link 7's tip is within the wall.

    Args:
        joint_angles_deg: Geometric joint angles, in canonical joint order.
        wall_limit_mm: How far link 7's tip may reach either side of the
            centreline, mm.
        center_deg: Feasible anchor; omitted means the neutral pose.

    Returns:
        The pose to send, a new array, and the factor it was scaled by: 1.0
        when the pose fits. Otherwise, bisect an inside/outside interval
        until its width is at most ``WALL_SCALE_TOLERANCE`` and return its
        inside endpoint of the final bracket.

    Raises:
        ValueError: If the pose is not 7 finite angles, or the wall is not a
            positive finite length.
    """
    pose = _validated_pose(joint_angles_deg, wall_limit_mm)
    center = (
        np.zeros(N_JOINTS)
        if center_deg is None
        else _validated_pose(center_deg, wall_limit_mm)
    )
    if center_deg is not None and abs(_lateral_tip_mm(center)) > wall_limit_mm:
        raise ValueError("center_deg must respect wall_limit_mm")
    offset = pose - center

    def fits(scale: float) -> bool:
        return abs(_lateral_tip_mm(center + scale * offset)) <= wall_limit_mm

    if abs(_lateral_tip_mm(pose)) <= wall_limit_mm:
        return pose, 1.0
    inside, outside = 0.0, 1.0
    while outside - inside > WALL_SCALE_TOLERANCE:
        middle = (inside + outside) / 2
        if fits(middle):
            inside = middle
        else:
            outside = middle
    return center + inside * offset, inside


def project_into_wall(
    joint_angles_deg: Sequence[float] | np.ndarray,
    wall_limit_mm: float,
    max_angle_deg: Sequence[float] | np.ndarray,
    *,
    center_deg: Sequence[float] | np.ndarray | None = None,
    radius_deg: Sequence[float] | np.ndarray | float | None = None,
) -> np.ndarray:
    """Numerically project a target onto the joint and clearance constraints.

    Minimize half the squared Euclidean distance in geometric joint degrees.
    SLSQP starts from a feasible scaled pose. Because the clearance constraint
    is nonlinear, the result is a local solution.

    Args:
        joint_angles_deg: Requested pose, in joint order.
        wall_limit_mm: Maximum absolute lateral tip displacement, in mm.
        max_angle_deg: Positive travel limit for each joint, in degrees.
        center_deg: Feasible center for a local action box and fallback.
        radius_deg: Scalar or per-joint local radius, required with a center.

    Returns:
        A new feasible pose, unchanged when the input already satisfies both
        constraints. The accepted correction is no larger than the feasible
        starting correction, within the optimization tolerance. Failed solves
        or invalid results fall back to the joint-clipped, scaled start pose.

    Raises:
        ValueError: If the input pose, clearance or joint limits are invalid.
    """
    pose = _validated_pose(joint_angles_deg, wall_limit_mm)
    limits = np.asarray(max_angle_deg, dtype=float)
    if (
        limits.shape != pose.shape
        or not np.all(np.isfinite(limits))
        or np.any(limits <= 0)
    ):
        raise ValueError(
            "max_angle_deg needs one positive finite limit per joint."
        )
    lower, upper = -limits, limits
    if center_deg is not None:
        mapping = JointActionMap(
            limits,
            action_mapping="centered",
            wall_limit_mm=wall_limit_mm,
            action_center_deg=center_deg,
            action_radius_deg=radius_deg,
        )
        lower, upper = mapping.lower, mapping.upper
    elif radius_deg is not None:
        raise ValueError("radius_deg requires center_deg")
    if (
        np.all((pose >= lower) & (pose <= upper))
        and abs(_lateral_tip_mm(pose)) <= wall_limit_mm
    ):
        return pose

    inner_limit = wall_limit_mm - min(
        _PROJECTION_MARGIN_MM, wall_limit_mm * WALL_SCALE_TOLERANCE
    )
    if center_deg is not None:
        # Keep a center on the boundary feasible, including a frozen pose.
        inner_limit = max(
            inner_limit, abs(_lateral_tip_mm(np.asarray(center_deg)))
        )
    start, _ = scale_into_wall(
        np.clip(pose, lower, upper), inner_limit, center_deg=center_deg
    )

    def objective(candidate: np.ndarray) -> float:
        return float(0.5 * np.sum((candidate - pose) ** 2))

    def clearance(candidate: np.ndarray) -> np.ndarray:
        lateral = _lateral_tip_mm(candidate)
        return np.array([inner_limit - lateral, inner_limit + lateral])

    result = minimize(
        objective,
        start,
        jac=lambda candidate: candidate - pose,
        method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints={"type": "ineq", "fun": clearance},
        options={
            "ftol": _PROJECTION_TOLERANCE,
            "maxiter": _PROJECTION_MAX_ITERATIONS,
        },
    )
    fitted = np.asarray(result.x, dtype=float)
    if (
        not result.success
        or fitted.shape != pose.shape
        or not np.all(np.isfinite(fitted))
        or np.any((fitted < lower) | (fitted > upper))
        or abs(_lateral_tip_mm(fitted)) > wall_limit_mm
        or objective(fitted) > objective(start) + _PROJECTION_TOLERANCE
    ):
        fitted = start
    return fitted


class SoftWall:
    """Correct targets and log the applied scale or projection distance.

    Valid poses remain unchanged. Failed projections fall back to scaling.
    """

    def __init__(
        self,
        name: str,
        wall_limit_mm: float,
        logger: Any,
        *,
        wall_violation: str = "scale",
        max_angle_deg: Sequence[float] | np.ndarray | None = None,
        center_deg: Sequence[float] | np.ndarray | None = None,
        radius_deg: Sequence[float] | np.ndarray | float | None = None,
    ) -> None:
        """Configure target correction for one actuator.

        Args:
            name: The driver's name, which prefixes the logged factor.
            wall_limit_mm: How far link 7's tip may reach either side of
                the centreline, mm.
            logger: Summary logger for radial scaling.
            wall_violation: Target correction method: ``scale`` or ``project``.
            max_angle_deg: Joint limits required for projection, in joint order.
            center_deg: Optional feasible center for target correction.
            radius_deg: Local target radius used by projection.

        Raises:
            ValueError: If the method is invalid or joint limits are missing.
        """
        if wall_violation not in ("scale", "project"):
            raise ValueError("wall_violation must be 'scale' or 'project'.")
        if wall_violation == "project" and max_angle_deg is None:
            raise ValueError("Projection requires max_angle_deg.")
        self._name = name
        self._wall_limit_mm = wall_limit_mm
        self._logger = logger
        self._scaled_yet = False
        self._held_yet = False
        self._wall_violation = wall_violation
        self._max_angle_deg = max_angle_deg
        self._center_deg = center_deg
        self._radius_deg = radius_deg

    def fit(
        self, joint_angles_deg: Sequence[float] | np.ndarray
    ) -> tuple[np.ndarray, float | None]:
        """Correct a target pose using the configured method and log the result.

        Args:
            joint_angles_deg: The seven joint angles, joint 1 first, in the
                foil's degrees.

        Returns:
            The corrected pose and its radial scale factor. Projection mode
            returns ``None`` for corrections, including scaling fallbacks;
            unchanged poses return 1.
        """
        if self._wall_violation == "project":
            assert (
                self._max_angle_deg is not None
            ), "Projection needs joint limits"
            pose = project_into_wall(
                joint_angles_deg,
                self._wall_limit_mm,
                self._max_angle_deg,
                center_deg=self._center_deg,
                radius_deg=self._radius_deg,
            )
            correction = float(np.linalg.norm(pose - joint_angles_deg))
            if logging_state.episode_start_time is not None:
                log_value(
                    value=correction,
                    prefix=f"{self._name}/wall_correction_deg",
                    logger_type="episodic",
                )
            return pose, 1.0 if correction == 0.0 else None
        pose, factor = scale_into_wall(
            joint_angles_deg, self._wall_limit_mm, center_deg=self._center_deg
        )
        # log_value requires an episode's start whenever episodic logging is
        # on, and it is on by default outside a run's launcher (the operator
        # tool, a test), where no episode has started: log only within one.
        if logging_state.episode_start_time is not None:
            log_value(
                value=factor,
                prefix=f"{self._name}/wall_scale",
                logger_type="episodic",
            )
        if factor < 1.0 and not self._scaled_yet:
            self._scaled_yet = True
            self._logger.info(
                f"Scaled target pose by {factor:.3f} for "
                f"wall_limit_mm={self._wall_limit_mm:g} mm. "
                f"Episode metric: {self._name}/wall_scale."
            )
        return pose, factor

    def guard(
        self, joint_angles_deg: Sequence[float] | np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Constrain a streamed pose and report the first correction."""
        pose, factor = scale_into_wall(joint_angles_deg, self._wall_limit_mm)
        if factor < 1.0 and not self._held_yet:
            self._held_yet = True
            self._logger.info(
                f"Scaled setpoint pose by {factor:.3f} to satisfy "
                f"wall_limit_mm={self._wall_limit_mm:g} mm."
            )
        return pose, factor


def step_pose(
    states: Sequence[trajectory.MotionState],
    targets: Sequence[float],
    limits: Sequence[trajectory.MotionLimits],
    dt: float,
    *,
    wall: SoftWall | None,
    joint_signs: Sequence[float] | None = None,
) -> tuple[tuple[trajectory.MotionState, ...], tuple[float, ...]]:
    """Advance synchronized joint motion and guard the emitted pose.

    Inputs are ordered by geometric joint index. Hardware supplies mounting
    signs to convert its wire angles for clearance checks; simulation uses
    geometric angles directly. The returned trajectory states hold positions
    and velocities before clearance correction. The returned setpoints are
    the positions after that correction.
    """
    trajectory_states = trajectory.step_together(states, targets, limits, dt)
    trajectory_positions = tuple(state.position for state in trajectory_states)
    guarded_setpoints = trajectory_positions
    if wall is not None and trajectory_positions:
        signs = (
            np.ones(len(trajectory_positions))
            if joint_signs is None
            else np.asarray(joint_signs)
        )
        guarded_pose, _ = wall.guard(np.asarray(trajectory_positions) * signs)
        guarded_setpoints = tuple(
            float(angle) for angle in guarded_pose * signs
        )
    return trajectory_states, guarded_setpoints

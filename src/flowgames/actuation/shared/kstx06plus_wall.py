"""Uniform target-pose scaling for both KSTX06plus backends.

Scaling preserves joint-angle signs and ratios. It constrains the final
link tip at the target pose, not the path taken to reach it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from flowgames.actuation.shared.kstx06plus import N_JOINTS, link_tip_mm
from flowgames.logging import log_value, logging_state

# The scale factor is found to within this, always on the wall's inside.
WALL_SCALE_TOLERANCE = 1e-6


def scale_into_wall(
    joint_angles_deg: Sequence[float] | np.ndarray, wall_limit_mm: float
) -> tuple[np.ndarray, float]:
    """Scales a pose toward neutral until link 7's tip is within the wall.

    Args:
        joint_angles_deg: Joint angles in geometric degrees, in joint order.
        wall_limit_mm: How far link 7's tip may reach either side of the
            centreline, mm.

    Returns:
        The pose to send, a new array, and the factor it was scaled by: 1.0
        when the pose fits. Otherwise, bisect an interval whose endpoints
        are inside and outside the limit, until its width is at most
        ``WALL_SCALE_TOLERANCE``, and return the inside endpoint. The tip
        need not move monotonically with scale; this finds a boundary,
        without claiming the largest feasible factor.

    Raises:
        ValueError: If the pose is not 7 finite angles, or the wall is not a
            positive finite length.
    """
    pose = np.array(joint_angles_deg, dtype=float)
    if pose.shape != (N_JOINTS,) or not np.all(np.isfinite(pose)):
        raise ValueError(
            f"scale_into_wall needs {N_JOINTS} finite joint "
            f"angles in degrees, got {joint_angles_deg!r}."
        )
    if (
        isinstance(wall_limit_mm, bool)
        or not isinstance(wall_limit_mm, (int, float))
        or not math.isfinite(wall_limit_mm)
        or wall_limit_mm <= 0
    ):
        raise ValueError(
            "wall_limit_mm must be a positive finite length, got "
            f"{wall_limit_mm!r}."
        )

    def fits(scale: float) -> bool:
        return abs(float(link_tip_mm(scale * pose)[1])) <= wall_limit_mm

    if fits(1.0):
        return pose, 1.0
    inside, outside = 0.0, 1.0
    while outside - inside > WALL_SCALE_TOLERANCE:
        middle = (inside + outside) / 2
        if fits(middle):
            inside = middle
        else:
            outside = middle
    return inside * pose, inside


class SoftWall:
    """Scale target poses and log each factor during an episode.

    Log the first scaled target once through the driver's summary logger.
    """

    def __init__(self, name: str, wall_limit_mm: float, logger: Any) -> None:
        """Builds a driver's wall.

        Args:
            name: The driver's name, which prefixes the logged factor.
            wall_limit_mm: How far link 7's tip may reach either side of
                the centreline, mm.
            logger: Summary logger for the first scaled target.
        """
        self._name = name
        self._wall_limit_mm = wall_limit_mm
        self._logger = logger
        self._scaled_yet = False

    def fit(
        self, joint_angles_deg: Sequence[float] | np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Fits a pose into the wall, as ``scale_into_wall`` does, and logs.

        Args:
            joint_angles_deg: The seven joint angles, joint 1 first, in the
                foil's degrees.

        Returns:
            The pose to send and the factor it was scaled by.
        """
        pose, factor = scale_into_wall(joint_angles_deg, self._wall_limit_mm)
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

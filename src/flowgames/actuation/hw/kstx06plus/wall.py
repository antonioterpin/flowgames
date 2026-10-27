"""The foil's soft wall: a pose scaled toward neutral until link 7's tip fits.

The soft wall keeps link 7's tip within ``wall_limit_mm`` of the foil's
centreline, either side. A pose whose tip already fits is sent as it is. One
past it is scaled toward neutral, every joint by the same factor: the largest
factor that keeps the tip within the wall, so the pose keeps each joint's
sign and the joints' proportions, and stays within its box. Neutral always
fits, and as a pose is scaled up from neutral its tip crosses the wall once,
so halving the factor finds where.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from flowgames.actuation.hw.kstx06plus.config import FOIL_JOINT_NODES
from flowgames.logging import log_value, logging_state

# The scale factor is found to within this, always on the wall's inside.
WALL_SCALE_TOLERANCE = 1e-6


def scale_into_wall(
    joint_angles_deg: Sequence[float] | np.ndarray, wall_limit_mm: float
) -> tuple[np.ndarray, float]:
    """Scales a pose toward neutral until link 7's tip is within the wall.

    Args:
        joint_angles_deg: The seven joint angles, joint 1 first, in the
            foil's degrees, each joint's mounting sign already applied.
        wall_limit_mm: How far link 7's tip may reach either side of the
            centreline, mm.

    Returns:
        The pose to send, a new array, and the factor it was scaled by: 1.0
        when the pose fits as it is, else the largest factor that fits, to
        within ``WALL_SCALE_TOLERANCE``.

    Raises:
        ValueError: If the pose is not 7 finite angles, or the wall is not a
            positive finite length.
    """
    # The chain geometry lives with the simulated foil, whose package imports
    # the joints' driver. Importing it at first use rather than with this
    # module lets the driver import this module without an import cycle.
    from flowgames.actuation.sim.kstx06plus.foil import (  # noqa: PLC0415
        link_tip_mm,
    )

    pose = np.array(joint_angles_deg, dtype=float)
    if pose.shape != (len(FOIL_JOINT_NODES),) or not np.all(np.isfinite(pose)):
        raise ValueError(
            f"scale_into_wall needs {len(FOIL_JOINT_NODES)} finite joint "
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
    """One driver's soft wall: it fits each pose, and says when it scales.

    Every pose's factor is logged as an episodic ``<name>/wall_scale``, 1
    when the pose fits as it is, and the first pose the wall scales is said
    once.
    """

    def __init__(self, name: str, wall_limit_mm: float, logger: Any) -> None:
        """Builds a driver's wall.

        Args:
            name: The driver's name, which prefixes the logged factor.
            wall_limit_mm: How far link 7's tip may reach either side of
                the centreline, mm.
            logger: Says the first scaled pose.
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
                f"The soft wall scaled a pose by {factor:.3f} to keep link "
                f"7's tip within {self._wall_limit_mm:g} mm; every pose's "
                f"factor is logged as {self._name}/wall_scale."
            )
        return pose, factor

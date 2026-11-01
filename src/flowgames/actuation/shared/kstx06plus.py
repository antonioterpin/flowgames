"""Foil link kinematics and pose constraints shared by both backends."""

from collections.abc import Sequence

import numpy as np

CHAIN_LENGTH_MM = 101.71
"""Distance from the first joint to the final link tip, in mm."""

JOINT_FRACTIONS: tuple[float, ...] = (
    0.0,
    0.116660048,
    0.233320095,
    0.349980143,
    0.466640191,
    0.583300238,
    0.699960286,
    1.0,
)
"""Joint and tip positions along the neutral chain, as length fractions."""

_LINK_LENGTHS_MM = np.diff(JOINT_FRACTIONS) * CHAIN_LENGTH_MM
N_JOINTS = len(_LINK_LENGTHS_MM)


def link_tip_mm(joint_angles_deg: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute the final link tip relative to the first joint, in mm.

    The x-axis follows the neutral foil toward the trailing edge; the
    y-axis is lateral. Angles use the geometric feedback convention.

    Args:
        joint_angles_deg: One pose, ``(N_JOINTS,)``, or a batch,
            ``(n, N_JOINTS)``, in joint order.

    Returns:
        Tip coordinates of shape ``(2,)`` or ``(n, 2)``.

    Raises:
        ValueError: If poses have the wrong shape or nonfinite angles.
    """
    angles = np.asarray(joint_angles_deg, dtype=float)
    if (
        angles.ndim not in (1, 2)
        or angles.shape[-1] != N_JOINTS
        or not np.all(np.isfinite(angles))
    ):
        raise ValueError(
            f"link_tip_mm needs {N_JOINTS} finite joint angles in degrees "
            f"per pose, got shape {angles.shape}."
        )
    theta = np.cumsum(np.deg2rad(-angles), axis=-1)
    return np.stack(
        [
            (np.cos(theta) * _LINK_LENGTHS_MM).sum(axis=-1),
            (np.sin(theta) * _LINK_LENGTHS_MM).sum(axis=-1),
        ],
        axis=-1,
    )


def tip_within_limit(
    joint_angles_deg: Sequence[float] | np.ndarray,
    wall_limit_mm: float | None,
) -> np.ndarray:
    """Check target poses against the configured lateral tip limit.

    This checks requested poses, not the path between poses.

    Args:
        joint_angles_deg: One pose or a batch, in geometric degrees.
        wall_limit_mm: Maximum lateral tip displacement, or ``None`` to
            disable the constraint.

    Returns:
        A boolean scalar or mask, with one entry per pose.

    Raises:
        ValueError: If a limit is nonpositive or nonfinite.
    """
    lateral = np.abs(link_tip_mm(joint_angles_deg)[..., 1])
    if wall_limit_mm is None:
        return np.ones(lateral.shape, dtype=bool)
    if not np.isfinite(wall_limit_mm) or wall_limit_mm <= 0:
        raise ValueError("wall_limit_mm must be positive and finite.")
    return np.asarray(lateral <= wall_limit_mm)

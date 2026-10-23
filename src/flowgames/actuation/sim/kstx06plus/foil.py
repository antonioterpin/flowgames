"""The KSTX06plus foil's shape, from its seven joint angles.

Built from the foil's measured geometry (:mod:`.foil_geometry`), in order:

1. **The chain.** Each joint angle adds to the one before it, so link i
   points along the sum of joints 1 to i. Walking the links gives every
   joint's position, joint 1 at the origin. A positive angle turns its
   links clockwise in the chain's frame: every joint at +5 deg lifts
   the leading edge above the trailing edge.
2. **The outline.** Each link's drawn outline is scaled, turned with its
   link and moved onto its joint, then one closed natural cubic spline
   through all 8 links is sampled at 100 points. This happens in the
   drawings' pixel space: each joint is projected with the scale of the
   link before it, and the y of joints 2 to 7 is mirrored.
3. **The profile.** The outline is scaled to unit chord in the order XFOIL
   and NeuralFoil read, adding the closing point (1, 0). It is not
   rotated, so the foil's tilt, its incidence, stays in the coordinates.
4. **The chord.** From the chain, not the outline: the fixed leading edge
   ahead of joint 1, to the trailing edge just past link 7's tip.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import foil_geometry as geometry
from .spline import sample_closed_spline

N_JOINTS = 7
PROFILE_POINTS = 101

_N_LINKS = N_JOINTS + 1
_LINK_LENGTHS_MM = (
    np.diff(np.asarray(geometry.JOINT_FRACTIONS)) * geometry.CHAIN_LENGTH_MM
)
_LEADING_EDGE_OFFSET_MM = geometry.ROOT_LINK_LENGTH_MM + geometry.NOSE_SKIN_MM
# How far the skin carries the trailing edge past link 7's tip, so that the
# neutral pose measures the setup's chord (about 1.56 mm).
_TRAILING_EDGE_CLOSURE_MM = (
    geometry.NEUTRAL_CHORD_MM
    - _LEADING_EDGE_OFFSET_MM
    - geometry.CHAIN_LENGTH_MM
)
_LINK_SCALES = np.asarray(geometry.LINK_SVG_SCALES)
_LINK_UPPER = tuple(np.asarray(p) for p in geometry.LINK_UPPER_POINTS)
_LINK_LOWER = tuple(np.asarray(p) for p in geometry.LINK_LOWER_POINTS)


@dataclass(frozen=True)
class FoilShape:
    """The foil's shape for one pose.

    Attributes:
        chord_m: Leading edge to trailing edge, m: 0.125 at the neutral
            pose, shorter as the foil bends.
        span_m: The skin's spanwise width, m; the same for every pose.
        coordinates: The profile at unit chord, shape ``(101, 2)``, read
            only. It starts just below the trailing edge, runs over the
            upper surface, round the leading edge and back along the lower
            surface, and ends on the trailing edge at (1, 0). The foil's
            tilt is kept.
    """

    chord_m: float
    span_m: float
    coordinates: np.ndarray


def foil_shape(joint_angles_deg: Sequence[float] | np.ndarray) -> FoilShape:
    """Builds the foil's shape for one pose.

    Args:
        joint_angles_deg: The seven joint angles, joint 1 first, in
            geometric degrees: the frame of the KSTX06plus feedback, with
            each joint's direction sign already applied.

    Returns:
        The chord, the span and the profile.

    Raises:
        ValueError: If the angles are not 7 finite numbers.
    """
    angles = np.asarray(joint_angles_deg, dtype=float)
    if angles.shape != (N_JOINTS,) or not np.all(np.isfinite(angles)):
        raise ValueError(
            f"foil_shape needs {N_JOINTS} finite joint angles in degrees, "
            f"got {joint_angles_deg!r}."
        )
    coordinates = _normalize(_outline_px(angles))
    coordinates.setflags(write=False)
    return FoilShape(
        chord_m=_chord_mm(angles) / 1000.0,
        span_m=geometry.SPAN_M,
        coordinates=coordinates,
    )


def link_tip_mm(joint_angles_deg: Sequence[float] | np.ndarray) -> np.ndarray:
    """Where link 7's tip sits relative to joint 1, mm, for one pose or many.

    From the chain the shape is built from: x along the neutral foil
    toward the trailing edge, y across it. The trailing edge's skin ends
    about 1.56 mm past this tip.

    Args:
        joint_angles_deg: Joint angles in geometric degrees, joint 1 first:
            shape ``(7,)`` for one pose or ``(n, 7)`` for many.

    Returns:
        Shape ``(2,)`` for one pose, else ``(n, 2)``.

    Raises:
        ValueError: If a pose is not 7 finite angles, or the angles are
            more than two-dimensional.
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
    theta = np.cumsum(np.deg2rad(_link_turns_deg(angles)), axis=-1)
    return np.stack(
        [
            (np.cos(theta) * _LINK_LENGTHS_MM).sum(axis=-1),
            (np.sin(theta) * _LINK_LENGTHS_MM).sum(axis=-1),
        ],
        axis=-1,
    )


def _link_turns_deg(angles: np.ndarray) -> np.ndarray:
    """How far each joint turns its link, counter-clockwise, degrees.

    A positive joint angle turns its link clockwise in the chain's frame,
    so that every joint at +5 deg lifts the leading edge above the
    trailing edge.

    Args:
        angles: The seven joint angles, degrees.

    Returns:
        The turns, shape ``(7,)``.
    """
    return -angles


def _joint_positions_mm(angles: np.ndarray) -> np.ndarray:
    """Joint 1 at the origin, then joints 2 to 7 and link 7's tip, mm.

    Args:
        angles: The seven joint angles, degrees.

    Returns:
        Positions, shape ``(8, 2)``.
    """
    theta = np.cumsum(np.deg2rad(_link_turns_deg(angles)))
    steps = np.column_stack(
        [np.cos(theta) * _LINK_LENGTHS_MM, np.sin(theta) * _LINK_LENGTHS_MM]
    )
    return np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])


def _link_pivots_px(angles: np.ndarray) -> np.ndarray:
    """Where each link is pinned, in the drawings' pixel space.

    Links 0 and 1 both pivot on joint 1, and link i on joint i. Joint i is
    projected with link i - 1's scale, and joints 2 to 7 are mirrored in y.

    Args:
        angles: The seven joint angles, degrees.

    Returns:
        Pivots, link 0 first, shape ``(8, 2)``.
    """
    joints = _joint_positions_mm(angles)[:N_JOINTS]
    s = geometry.PROFILE_PIXEL_SCALE
    offset = s * 100.0
    sign_y = np.ones(N_JOINTS)
    sign_y[1:] = -1.0
    scales = _LINK_SCALES[:N_JOINTS]
    pixels = np.column_stack(
        [
            s * scales[:, 0] * joints[:, 0] + offset,
            sign_y * s * scales[:, 1] * joints[:, 1] + offset,
        ]
    )
    return np.vstack([[offset, offset], pixels])


def _outline_px(angles: np.ndarray) -> np.ndarray:
    """The closed outline around all 8 links, in pixel space.

    Args:
        angles: The seven joint angles, degrees.

    Returns:
        100 points along the closed spline, shape ``(100, 2)``.
    """
    theta_deg = np.cumsum(_link_turns_deg(angles))
    pivots = _link_pivots_px(angles)
    s = geometry.PROFILE_PIXEL_SCALE
    uppers, lowers = [], []
    for link in range(_N_LINKS):
        rotation_deg = 180.0 if link == 0 else -theta_deg[link - 1] - 180.0
        scale_x, scale_y = _LINK_SCALES[link]
        upper, lower = (
            _place(points, pivots[link], rotation_deg, scale_x * s, scale_y * s)
            for points in (_LINK_UPPER[link], _LINK_LOWER[link])
        )
        uppers.append(upper)
        lowers.append(lower)
    # Upper surfaces from the tail forward, then lower surfaces back.
    points = np.vstack(
        uppers[::-1] + [np.flip(lower, axis=0) for lower in lowers]
    )
    return sample_closed_spline(points, num_samples=PROFILE_POINTS - 1)


def _place(
    points: np.ndarray,
    pivot: np.ndarray,
    rotation_deg: float,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    """Scales, then rotates, then moves a link's outline points onto its pivot.

    Args:
        points: The outline points, relative to the link's pivot.
        pivot: Where the pivot goes.
        rotation_deg: Rotation about the pivot, degrees.
        scale_x: Scale along x, applied before rotating.
        scale_y: Scale along y, applied before rotating.

    Returns:
        The placed points.
    """
    angle = np.radians(rotation_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    scaled = np.array([points[:, 0] * scale_x, points[:, 1] * scale_y]).T
    return (rotation @ scaled.T).T + pivot


def _normalize(outline: np.ndarray) -> np.ndarray:
    """Scales the pixel-space outline to unit chord, XFOIL's way round.

    In pixel space the trailing edge has the largest x and the leading edge
    the smallest. The trailing edge moves to (1, 0), the outline is scaled
    by 1 / (their distance), the closing (1, 0) is added, then y is
    mirrored and the order reversed. Nothing is rotated.

    Args:
        outline: The outline, shape ``(100, 2)``.

    Returns:
        The profile, shape ``(101, 2)``.
    """
    trailing_edge = outline[np.argmax(outline[:, 0])]
    leading_edge = outline[np.argmin(outline[:, 0])]
    scale = 1.0 / np.linalg.norm(leading_edge - trailing_edge)
    profile = (outline - trailing_edge) * scale + np.array([1.0, 0.0])
    profile = np.vstack([[1.0, 0.0], profile]) * np.array([1.0, -1.0])
    return profile[::-1].copy()


def _chord_mm(angles: np.ndarray) -> float:
    """Leading edge to trailing edge, mm, from the chain.

    Args:
        angles: The seven joint angles, degrees.

    Returns:
        The chord, mm.
    """
    theta = np.cumsum(np.deg2rad(_link_turns_deg(angles)))
    tip_x = (np.cos(theta) * _LINK_LENGTHS_MM).sum()
    tip_y = (np.sin(theta) * _LINK_LENGTHS_MM).sum()
    last = np.deg2rad(_link_turns_deg(angles).sum())
    trailing_x = tip_x + _TRAILING_EDGE_CLOSURE_MM * np.cos(last)
    trailing_y = tip_y + _TRAILING_EDGE_CLOSURE_MM * np.sin(last)
    return float(np.hypot(trailing_x + _LEADING_EDGE_OFFSET_MM, trailing_y))

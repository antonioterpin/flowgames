"""Geometry checks for boundaries in arbitrary dimensions."""

import itertools
import math

import numpy as np
import pytest

from flowgames.geometry.boundary import find_boundary, polygon_area


@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_simplex_boundary_and_volume(dimension: int) -> None:
    """A simplex retains every face and measures volume in input units."""
    scales = np.arange(1, dimension + 1, dtype=float)
    points = np.vstack([np.zeros(dimension), np.diag(scales)]) + 13
    boundary = find_boundary(points)

    expected = set(itertools.combinations(range(dimension + 1), dimension))
    assert set(boundary.facets) == expected, "Every simplex face is exposed"
    assert boundary.trusted, "A simplex has one closed boundary"
    assert boundary.volume == pytest.approx(
        np.prod(scales) / math.factorial(dimension)
    ), "Volume uses the original coordinate scales"


def test_cube_boundary_excludes_interior_samples() -> None:
    """Triangular faces enclose the cube without the center sample."""
    points = np.array([*itertools.product([0.0, 1.0], repeat=3), (0.5,) * 3])
    boundary = find_boundary(points)

    assert set(boundary.indices) == set(range(8)), "Only cube corners remain"
    assert boundary.trusted, "The cube has one connected closed surface"
    assert boundary.volume == pytest.approx(1.0), "Unit cube volume"
    assert len(boundary.facets) == 12, "Two triangles cover each cube face"


def test_disconnected_components_are_not_trusted() -> None:
    """Two separated tetrahedra do not count as one closed boundary."""
    tetrahedron = np.vstack([np.zeros(3), np.eye(3)])
    points = np.vstack([tetrahedron, tetrahedron + 10])
    boundary = find_boundary(points, alpha=0.3)

    assert not boundary.closed, "Separated components fail connectivity"
    assert not boundary.trusted, "Disconnected outcomes cannot be trusted"
    assert boundary.volume == pytest.approx(1 / 3), "Only tetrahedra count"


@pytest.mark.parametrize(
    "points",
    [np.zeros((5, 3)), np.eye(3), np.full((4, 3), np.nan), np.zeros(4)],
    ids=["coplanar", "too-few", "nonfinite", "not-a-matrix"],
)
def test_invalid_clouds_raise_value_error(points: np.ndarray) -> None:
    """Reject missing dimensions, nonfinite coordinates and flat clouds."""
    with pytest.raises(ValueError, match=r"Boundary|boundary"):
        find_boundary(points)


@pytest.mark.parametrize("alpha", [-1.0, math.nan])
def test_invalid_radius_is_rejected(alpha: float) -> None:
    """Invalid radius values must not silently produce an empty boundary."""
    with pytest.raises(ValueError, match="alpha"):
        find_boundary(np.array([[0, 0], [1, 0], [0, 1]]), alpha=alpha)


def _grid_square() -> np.ndarray:
    """An 11 x 11 grid filling the unit square."""
    axis = np.linspace(0.0, 1.0, 11)
    return np.array([[x, y] for x in axis for y in axis])


def _half_ring() -> np.ndarray:
    """Points between radius 1 and 2, over the upper half plane."""
    radii = np.linspace(1.0, 2.0, 6)
    angles = np.linspace(0.0, math.pi, 41)
    return np.array(
        [[r * math.cos(a), r * math.sin(a)] for r in radii for a in angles]
    )


# --------------------------------------------------------------------- #
# The boundary
# --------------------------------------------------------------------- #
def test_a_filled_square_is_bounded_by_its_perimeter() -> None:
    """The boundary contains all 40 perimeter points in loop order."""
    points = _grid_square()

    boundary = find_boundary(points)

    assert (
        boundary.trusted
    ), f"The square's boundary must be trusted: {boundary}"
    on_edge = {
        i for i, (x, y) in enumerate(points) if min(x, y, 1 - x, 1 - y) < 1e-9
    }
    assert set(boundary.indices) == on_edge, (
        f"The boundary must be the square's 40 edge points, got "
        f"{len(boundary.indices)}"
    )
    assert polygon_area(points[boundary.indices]) == pytest.approx(
        1.0
    ), "Walked in loop order, the boundary must enclose the unit square"


def test_a_half_ring_is_bounded_on_its_inner_arc_too() -> None:
    """The estimated boundary follows both arcs of the half ring."""
    points = _half_ring()

    boundary = find_boundary(points)

    radii = np.hypot(*points[boundary.indices].T)
    assert boundary.trusted, f"The ring's boundary must be trusted: {boundary}"
    assert (
        radii < 1.0 + 1e-9
    ).sum() >= 30, "The inner arc, radius 1, must be on the boundary"
    ring_area = 1.5 * math.pi
    assert polygon_area(points[boundary.indices]) == pytest.approx(
        ring_area, rel=0.05
    ), f"The boundary must enclose the half ring's {ring_area:.2f}"


def test_a_ball_too_small_breaks_the_loop_and_says_so() -> None:
    """An open boundary produced by a fixed radius fails validation."""
    boundary = find_boundary(_half_ring(), alpha=0.01)

    assert not boundary.closed, "This radius must produce an open boundary"
    assert not boundary.trusted, "An open boundary must not be trusted"


@pytest.mark.parametrize(
    ("points", "match"),
    [
        (np.array([[0.0, 0.0], [1.0, 1.0]]), "at least 3"),
        (
            np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
            "full-dimensional",
        ),
        (np.zeros((5, 3)), "full-dimensional"),
    ],
    ids=["two-points", "collinear", "three-columns"],
)
def test_a_cloud_with_no_inside_is_refused(
    points: np.ndarray, match: str
) -> None:
    """Reject inputs without at least three noncollinear two-output points."""
    with pytest.raises(ValueError, match=match):
        find_boundary(points)


def test_the_area_of_a_loop_does_not_depend_on_its_direction() -> None:
    """Reversing polygon vertex order preserves the computed area."""
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    assert polygon_area(square) == pytest.approx(
        1.0
    ), "Counterclockwise vertices must give unit area"
    assert polygon_area(square[::-1]) == pytest.approx(
        1.0
    ), "Clockwise vertices must give unit area"

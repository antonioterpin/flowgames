"""Alpha-shape boundaries for point clouds in two or more dimensions.

Coordinates are standardized before triangulation. Retained simplices have
circumradius at most ``alpha``; faces shared by two simplices are interior.
Automatic selection chooses the smallest radius producing one connected
closed boundary containing every convex-hull vertex. This geometric check
does not establish statistical confidence or reject outliers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError


@dataclass(frozen=True)
class Boundary:
    """Boundary geometry with indices referring to the original input rows.

    Attributes:
        indices: Boundary vertices, in loop order for a closed 2D boundary
            and sorted by input index otherwise.
        facets: Boundary faces, each containing ``dimension`` vertex indices.
            These are edges in 2D and triangles in 3D.
        volume: Enclosed area or volume, in the original coordinate units.
        alpha: Circumradius threshold in standardized coordinates;
            infinite when automatic selection falls back to the convex hull.
        closed: Whether the boundary is connected and every ridge belongs to
            exactly two faces. False if automatic selection failed.
        holds_hull: Whether every convex-hull vertex is on the boundary.
        n_points: Number of input rows.
    """

    indices: list[int]
    facets: list[tuple[int, ...]]
    volume: float
    alpha: float
    closed: bool
    holds_hull: bool
    n_points: int

    @property
    def trusted(self) -> bool:
        """Whether the boundary passes connectivity and hull checks."""
        return self.closed and self.holds_hull


def find_boundary(points: np.ndarray, alpha: float | None = None) -> Boundary:
    """Estimate the boundary and enclosed volume of a point cloud.

    Args:
        points: Finite coordinates of shape ``(n, dimension)``, with at least
            ``dimension + 1`` points spanning two or more dimensions.
        alpha: Nonnegative circumradius threshold in standardized units.
            ``None`` selects the smallest radius passing the boundary checks.

    Returns:
        Boundary faces and enclosed volume. If automatic selection fails,
        return the convex hull with ``closed=False``.

    Raises:
        ValueError: If coordinates are nonfinite, the cloud does not span
            its dimensions, or the radius is negative or NaN.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("Boundary input must have shape (n, dimension >= 2).")
    dimension = points.shape[1]
    if len(points) <= dimension:
        raise ValueError(f"A boundary needs at least {dimension + 1} points.")
    if not np.isfinite(points).all():
        raise ValueError("Boundary coordinates must be finite.")
    if alpha is not None and (math.isnan(alpha) or alpha < 0):
        raise ValueError("alpha must be nonnegative and not NaN.")

    spread = points.std(axis=0)
    scaled = (points - points.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    try:
        triangulation = Delaunay(scaled)
        hull = ConvexHull(scaled)
    except QhullError as error:
        raise ValueError(
            "Boundary points must span a full-dimensional cloud."
        ) from error
    simplices = triangulation.simplices
    radii = _circumradii(scaled, simplices)
    hull_vertices = set(map(int, hull.vertices))

    if alpha is None:
        selected = _select_alpha(simplices, radii, hull_vertices)
        if selected is None:
            return Boundary(
                indices=list(map(int, hull.vertices)),
                facets=sorted(
                    tuple(sorted(map(int, face))) for face in hull.simplices
                ),
                volume=float(hull.volume * np.prod(spread)),
                alpha=math.inf,
                closed=False,
                holds_hull=True,
                n_points=len(points),
            )
        alpha, facets = selected
    else:
        facets = _boundary_facets(
            simplices[(radii <= alpha) & np.isfinite(radii)]
        )

    vertices = {vertex for face in facets for vertex in face}
    closed = _is_closed(facets)
    retained = points[simplices[(radii <= alpha) & np.isfinite(radii)]]
    determinants = np.linalg.det(retained[:, 1:] - retained[:, :1])
    return Boundary(
        indices=(
            _walk(facets) if dimension == 2 and closed else sorted(vertices)
        ),
        facets=sorted(facets),
        volume=float(np.abs(determinants).sum() / math.factorial(dimension)),
        alpha=float(alpha),
        closed=closed,
        holds_hull=hull_vertices <= vertices,
        n_points=len(points),
    )


def polygon_area(loop: np.ndarray) -> float:
    """Compute the area of a 2D polygon independently of vertex orientation.

    Args:
        loop: Polygon vertices in loop order, shape ``(n, 2)``.

    Returns:
        Area in the product of the two coordinate units.
    """
    x, y = np.asarray(loop, dtype=np.float64).T
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _circumradii(points: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """Solve simplex circumspheres; degenerate simplices get infinite radii."""
    vertices = points[simplices]
    edges = vertices[:, 1:] - vertices[:, :1]
    valid = np.abs(np.linalg.det(edges)) > np.finfo(float).eps
    radii = np.full(len(simplices), math.inf)
    centers = np.linalg.solve(
        2 * edges[valid], np.sum(edges[valid] ** 2, axis=-1)[..., None]
    )[..., 0]
    radii[valid] = np.linalg.norm(centers, axis=1)
    return radii


def _faces(simplex: Sequence[int]) -> list[tuple[int, ...]]:
    """List the faces of a simplex, using sorted vertex indices."""
    return list(combinations(sorted(map(int, simplex)), len(simplex) - 1))


def _boundary_facets(simplices: np.ndarray) -> set[tuple[int, ...]]:
    """Keep faces belonging to exactly one simplex in a triangulation."""
    facets: set[tuple[int, ...]] = set()
    for simplex in simplices:
        facets.symmetric_difference_update(_faces(simplex))
    return facets


def _is_closed(facets: set[tuple[int, ...]]) -> bool:
    """Require two faces per ridge and a connected graph of adjacent faces."""
    if not facets:
        return False
    ridges: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for index, face in enumerate(facets):
        for ridge in _faces(face):
            ridges[ridge].append(index)
    if any(len(neighbors) != 2 for neighbors in ridges.values()):
        return False
    adjacency: dict[int, list[int]] = defaultdict(list)
    for first, second in ridges.values():
        adjacency[first].append(second)
        adjacency[second].append(first)
    seen: set[int] = set()
    stack = [0]
    while stack:
        face = stack.pop()
        if face not in seen:
            seen.add(face)
            stack.extend(adjacency[face])
    return len(seen) == len(facets)


def _walk(facets: set[tuple[int, ...]]) -> list[int]:
    """Order a closed 2D boundary, starting at its smallest input index."""
    adjacency: dict[int, list[int]] = defaultdict(list)
    for first, second in sorted(facets):
        adjacency[first].append(second)
        adjacency[second].append(first)
    start = min(adjacency)
    loop = [start]
    previous, node = start, adjacency[start][0]
    while node != start:
        loop.append(node)
        following = next(
            vertex for vertex in adjacency[node] if vertex != previous
        )
        previous, node = node, following
    return loop


def _select_alpha(
    simplices: np.ndarray, radii: np.ndarray, hull: set[int]
) -> tuple[float, set[tuple[int, ...]]] | None:
    """Add simplices by radius and select the first valid closed boundary."""
    facets: set[tuple[int, ...]] = set()
    order = np.argsort(radii, kind="stable")
    order = order[np.isfinite(radii[order])]
    groups = np.split(order, np.flatnonzero(np.diff(radii[order])) + 1)
    for group in groups:
        if not len(group):
            continue
        for simplex in simplices[group]:
            facets.symmetric_difference_update(_faces(simplex))
        if hull <= {
            vertex for face in facets for vertex in face
        } and _is_closed(facets):
            return float(radii[group[0]]), facets
    return None

"""The boundary of a cloud of two-output outcomes, by a rolling ball.

Roll a ball round the outside of the cloud; the points it touches are
the boundary. Computed the equivalent way: scale both outputs to unit
spread, so the ball is round whatever their units, Delaunay-triangulate
the cloud, drop every triangle whose circumradius exceeds the ball's
radius ``alpha``, and keep the edges left on exactly one triangle. A
hollow or crescent-shaped cloud keeps its inner edge, which a convex
hull would miss.

The ball is not guessed: it is the smallest whose boundary is a single
closed loop and holds every point of the convex hull, the outermost
points by definition. When no ball manages both, the convex hull is the
boundary, flagged as not closed. One distant outlier can force a large
ball and so a coarser boundary; ``alpha`` is reported to show it.

``write_boundary_report`` writes a campaign's boundary, its growth trial
by trial, and two figures.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
from matplotlib.figure import Figure
from scipy.spatial import ConvexHull, Delaunay, QhullError

from experiments.open_loop_optimization.shared.solvers.base import Trial

_EDGES = ((0, 1), (1, 2), (2, 0))


class _GrowthRow(TypedDict):
    """The boundary of a campaign's first ``n`` trials."""

    n: int
    boundary_points: int
    boundary_area: float
    alpha: float
    trusted: bool


@dataclass(frozen=True)
class Boundary:
    """A cloud's boundary, and whether it can be trusted.

    Attributes:
        indices: The boundary points, as indices into the cloud, in order
            round the loop when it is closed.
        alpha: The ball's radius, in units of each output's spread;
            infinite for the convex-hull fallback.
        closed: Whether the boundary is a single closed loop.
        holds_hull: Whether every convex-hull point is on it.
        n_points: The size of the cloud.
    """

    indices: list[int]
    alpha: float
    closed: bool
    holds_hull: bool
    n_points: int

    @property
    def trusted(self) -> bool:
        """Whether it is one closed loop holding every hull point."""
        return self.closed and self.holds_hull


def find_boundary(points: np.ndarray, alpha: float | None = None) -> Boundary:
    """The cloud's boundary, by a rolling ball.

    Args:
        points: The cloud, shape ``(n, 2)``: one row per outcome.
        alpha: The ball's radius in units of each output's spread; the
            smallest trusted one when ``None``.

    Returns:
        The boundary. When no ball gives a trusted one, the convex hull,
        with ``closed`` False.

    Raises:
        ValueError: If the cloud is not two outputs, has fewer than three
            points, or lies on one line.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"A boundary is drawn round two outputs, got shape {points.shape}."
        )
    if len(points) < 3:
        raise ValueError(
            f"A boundary needs at least 3 points, got {len(points)}."
        )
    spread = points.std(axis=0)
    scaled = (points - points.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    try:
        triangles = Delaunay(scaled).simplices
        hull = {int(v) for v in ConvexHull(scaled).vertices}
    except QhullError as error:
        raise ValueError(
            "The cloud lies on one line, so it has no inside to bound."
        ) from error
    radii = _circumradii(scaled, triangles)

    if alpha is not None:
        adjacency = _boundary_edges(triangles, radii <= alpha)
        closed = _is_one_loop(adjacency)
        return Boundary(
            indices=_walk(adjacency) if closed else sorted(adjacency),
            alpha=float(alpha),
            closed=closed,
            holds_hull=hull <= set(adjacency),
            n_points=len(points),
        )

    found = _smallest_trusted_alpha(triangles, radii, hull, len(points))
    if found is not None:
        return Boundary(
            indices=_walk(found[1]),
            alpha=found[0],
            closed=True,
            holds_hull=True,
            n_points=len(points),
        )
    return Boundary(
        indices=[int(v) for v in ConvexHull(scaled).vertices],
        alpha=math.inf,
        closed=False,
        holds_hull=True,
        n_points=len(points),
    )


def polygon_area(loop: np.ndarray) -> float:
    """The area a loop encloses, whichever way round it runs.

    Args:
        loop: The loop's points in order, shape ``(n, 2)``.

    Returns:
        The area, in the product of the two outputs' units.
    """
    x, y = np.asarray(loop, dtype=np.float64).T
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def write_boundary_report(
    *,
    trials: Sequence[Trial],
    outputs: Sequence[str],
    out_dir: Path,
    start_size: int,
) -> None:
    """Writes a campaign's boundary, its growth and two figures.

    Only trials with both outputs, finite, take part.

    - ``boundary.csv``: the boundary's trials in loop order, with their
      outputs and parameters.
    - ``boundary_growth.csv``: for every count of trials from 3, the
      boundary's size, area, ball and whether it is trusted.
    - ``boundary.png``: the cloud, coloured by trial, the second output
      across and the first up, with the boundary of the first
      ``start_size`` trials dashed and the final one solid.
    - ``boundary_growth.png``: the boundary's area as trials arrive.

    Args:
        trials: The campaign's trials, in the order measured.
        outputs: The two outputs, as named in each trial's scores.
        out_dir: Where the files are written.
        start_size: How many trials made the campaign's start.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = [t for t in trials if _has_outputs(t, outputs)]
    points = np.array([[t.scores[o] for o in outputs] for t in kept])
    boundary = find_boundary(points)
    params = list(kept[0].params) if kept else []

    with (out_dir / "boundary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["boundary_order", "trial_id", *outputs, *params])
        for order, index in enumerate(boundary.indices):
            trial = kept[index]
            writer.writerow(
                [
                    order,
                    trial.trial_id,
                    *(trial.scores[o] for o in outputs),
                    *(trial.params[p] for p in params),
                ]
            )

    growth = [_growth_row(points[:n], n) for n in range(3, len(points) + 1)]
    with (out_dir / "boundary_growth.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "n",
                "boundary_points",
                "boundary_area",
                "alpha",
                "trusted",
            ],
        )
        writer.writeheader()
        writer.writerows(growth)

    _draw_cloud(points, boundary, start_size, outputs, out_dir / "boundary.png")
    _draw_growth(growth, out_dir / "boundary_growth.png")


def _has_outputs(trial: Trial, outputs: Sequence[str]) -> bool:
    """Whether the trial has both outputs, finite."""
    values = [trial.scores.get(o) for o in outputs]
    return all(isinstance(v, int | float) and math.isfinite(v) for v in values)


def _growth_row(points: np.ndarray, n: int) -> _GrowthRow:
    """The boundary of the first ``n`` outcomes, as one growth row.

    Args:
        points: The first ``n`` outcomes.
        n: Their count.

    Returns:
        The row; an empty boundary while the outcomes lie on one line.
    """
    try:
        boundary = find_boundary(points)
    except ValueError:
        return {
            "n": n,
            "boundary_points": 0,
            "boundary_area": 0.0,
            "alpha": math.nan,
            "trusted": False,
        }
    return {
        "n": n,
        "boundary_points": len(boundary.indices),
        "boundary_area": polygon_area(points[boundary.indices]),
        "alpha": boundary.alpha,
        "trusted": boundary.trusted,
    }


def _draw_cloud(
    points: np.ndarray,
    boundary: Boundary,
    start_size: int,
    outputs: Sequence[str],
    path: Path,
) -> None:
    """The cloud, coloured by trial, with the start's and final boundary."""
    figure = Figure(figsize=(7, 6))
    axes = figure.subplots()
    order = np.arange(len(points))
    dots = axes.scatter(
        points[:, 1], points[:, 0], c=order, s=12, cmap="viridis"
    )
    figure.colorbar(dots, ax=axes, label="trial")
    if start_size >= 3:
        try:
            start = find_boundary(points[:start_size])
            loop = points[start.indices + start.indices[:1]]
            axes.plot(loop[:, 1], loop[:, 0], "--", color="grey", label="start")
        except ValueError:
            pass
    loop = points[boundary.indices + boundary.indices[:1]]
    axes.plot(loop[:, 1], loop[:, 0], "-", color="crimson", label="boundary")
    axes.set_xlabel(outputs[1])
    axes.set_ylabel(outputs[0])
    axes.legend()
    figure.savefig(path, dpi=120)


def _draw_growth(growth: list[_GrowthRow], path: Path) -> None:
    """The boundary's area against the number of trials."""
    figure = Figure(figsize=(7, 4))
    axes = figure.subplots()
    axes.plot(
        [row["n"] for row in growth],
        [row["boundary_area"] for row in growth],
        color="crimson",
    )
    axes.set_xlabel("trials")
    axes.set_ylabel("boundary area")
    figure.savefig(path, dpi=120)


def _circumradii(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Every triangle's circumradius; infinite for a flat one."""
    a, b, c = (points[triangles[:, i]] for i in range(3))
    ab = np.linalg.norm(a - b, axis=1)
    bc = np.linalg.norm(b - c, axis=1)
    ca = np.linalg.norm(c - a, axis=1)
    s = (ab + bc + ca) / 2.0
    area = np.sqrt(np.maximum(s * (s - ab) * (s - bc) * (s - ca), 1e-300))
    return ab * bc * ca / (4.0 * area)


def _boundary_edges(
    triangles: np.ndarray, keep: np.ndarray
) -> dict[int, list[int]]:
    """The neighbours of each point along edges on one kept triangle."""
    counts: dict[tuple[int, int], int] = {}
    for triangle in triangles[keep]:
        for i, j in _EDGES:
            a, b = int(triangle[i]), int(triangle[j])
            edge = (min(a, b), max(a, b))
            counts[edge] = counts.get(edge, 0) + 1
    adjacency: dict[int, list[int]] = {}
    for (a, b), seen in counts.items():
        if seen == 1:
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)
    return adjacency


def _is_one_loop(adjacency: dict[int, list[int]]) -> bool:
    """Whether the edges make exactly one cycle."""
    if not adjacency or any(len(n) != 2 for n in adjacency.values()):
        return False
    seen: set[int] = set()
    stack = [next(iter(adjacency))]
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(adjacency[node])
    return len(seen) == len(adjacency)


def _walk(adjacency: dict[int, list[int]]) -> list[int]:
    """One closed loop's points in order, from its smallest index."""
    start = min(adjacency)
    loop = [start]
    previous, node = None, start
    while True:
        forward = [n for n in adjacency[node] if n != previous]
        if not forward or forward[0] == start:
            return loop
        previous, node = node, forward[0]
        loop.append(node)


def _smallest_trusted_alpha(
    triangles: np.ndarray, radii: np.ndarray, hull: set[int], n_points: int
) -> tuple[float, dict[int, list[int]]] | None:
    """The smallest ball whose boundary is trusted, and its edges.

    Adds triangles by circumradius, ties together, and keeps running
    counts of the points whose boundary degree is not 0 or 2 and of the
    hull points on the boundary; only when both allow it is the
    boundary rebuilt and checked for being one loop. Rebuilding for
    every candidate instead costs the square of the cloud.

    Args:
        triangles: The triangulation.
        radii: Each triangle's circumradius.
        hull: The convex hull's points.
        n_points: The size of the cloud.

    Returns:
        ``(alpha, adjacency)``, or ``None`` if no ball gives one.
    """
    counts: dict[tuple[int, int], int] = {}
    degree = np.zeros(n_points, dtype=np.int64)
    on_hull = np.zeros(n_points, dtype=bool)
    on_hull[list(hull)] = True
    odd = covered = 0

    order = np.argsort(radii, kind="stable")
    start = 0
    while start < len(order):
        candidate = radii[order[start]]
        stop = start
        while stop < len(order) and radii[order[stop]] == candidate:
            triangle = triangles[order[stop]]
            for i, j in _EDGES:
                a, b = int(triangle[i]), int(triangle[j])
                edge = (min(a, b), max(a, b))
                counts[edge] = counts.get(edge, 0) + 1
                # One triangle makes an edge boundary, a second inside.
                step = 1 if counts[edge] == 1 else -1
                for vertex in edge:
                    before = int(degree[vertex])
                    after = before + step
                    degree[vertex] = after
                    odd += (after not in (0, 2)) - (before not in (0, 2))
                    if on_hull[vertex]:
                        covered += (after > 0) - (before > 0)
            stop += 1
        start = stop
        if odd or covered < len(hull):
            continue
        adjacency = _boundary_edges(triangles, radii <= candidate)
        if _is_one_loop(adjacency):
            return float(candidate), adjacency
    return None

"""Estimate boundaries of two-dimensional outcomes using alpha shapes.

Both outputs are standardized before Delaunay triangulation. Triangles
with circumradius greater than ``alpha`` are removed. Edges belonging to
exactly one remaining triangle form the boundary, which can follow
concave regions of the data.

Automatic selection uses the smallest ``alpha`` that produces a single
closed loop containing every convex-hull vertex on the boundary. If no
such value exists, the function returns the convex hull with
``closed=False`` to indicate that selection failed. Outliers can require
a larger ``alpha`` and reduce boundary detail; the report includes the
selected value.

``write_boundary_report`` saves boundary vertices, area estimates as
measurements accumulate, and plots of the outcomes and area estimates.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import goggles as gg
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.spatial import ConvexHull, Delaunay, QhullError

from experiments.open_loop_optimization.shared.solvers.base import Trial

_EDGES = ((0, 1), (1, 2), (2, 0))


class _GrowthRow(TypedDict):
    """Boundary statistics for the first ``n`` valid trials."""

    n: int
    boundary_points: int
    boundary_area: float
    alpha: float
    trusted: bool


@dataclass(frozen=True)
class Boundary:
    """Boundary vertices and checks for a closed loop covering the hull.

    Attributes:
        indices: Indices into the input points, ordered along the boundary
            when it is closed.
        alpha: Circumradius threshold in standardized output units;
            infinite for the convex-hull fallback.
        closed: Whether the boundary is a single closed loop.
        holds_hull: Whether every convex-hull vertex is on the boundary.
        n_points: Number of input points.
    """

    indices: list[int]
    alpha: float
    closed: bool
    holds_hull: bool
    n_points: int

    @property
    def trusted(self) -> bool:
        """Whether the boundary is one closed loop with all hull vertices."""
        return self.closed and self.holds_hull


def find_boundary(points: np.ndarray, alpha: float | None = None) -> Boundary:
    """Compute an alpha-shape boundary for two-dimensional outcomes.

    Args:
        points: Outcomes of shape ``(n, 2)``, one row per measurement.
        alpha: Circumradius threshold in standardized output units.
            ``None`` selects the smallest value passing both boundary
            checks.

    Returns:
        The boundary and its checks. If automatic selection fails,
        return the convex hull with ``closed=False``.

    Raises:
        ValueError: If the input does not have two outputs, has fewer
            than three points, or is collinear.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"Boundary input must have two outputs, got shape {points.shape}."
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
            "Cannot estimate a boundary when all points lie on one line."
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
    """Compute polygon area independently of vertex orientation.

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
    logger: gg.GogglesLogger | None = None,
) -> None:
    """Save boundary vertices, area estimates and plots for a search.

    Include only trials with finite values for both outputs.

    - ``boundary.csv``: boundary trials with their outputs and parameters,
      ordered along the boundary when it is closed.
    - ``boundary_growth.csv``: vertex count, area, ``alpha`` and boundary
      checks for each prefix of at least three valid trials.
    - ``boundary.png``: outcomes colored by trial order, with the second
      output on the horizontal axis and the first on the vertical axis.
      The initial boundary is dashed and the final boundary is solid.
    - ``boundary_growth.png``: estimated area versus valid trial count.

    Args:
        trials: The campaign's trials, in the order measured.
        outputs: The two outputs, as named in each trial's scores.
        out_dir: Where the files are written.
        start_size: Number of initial evaluations used for comparison.
        logger: Goggles destination for metrics, tables and figures.
            Handlers remain owned by the caller.
    """
    logger = (
        logger
        if logger is not None
        else gg.get_logger(
            __name__,
            scope="flowgames.experiments.open_loop_optimization",
            with_metrics=True,
        )
    )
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

    logger.artifact(
        [asdict(kept[i]) for i in boundary.indices],
        step=len(kept),
        name="boundary",
        format="json",
    )
    logger.artifact(
        growth, step=len(kept), name="boundary_growth", format="json"
    )
    logger.dictionary("boundary", dict(growth[-1]), step=len(kept))
    figures = {
        "boundary": _draw_cloud(
            points, boundary, start_size, outputs, out_dir / "boundary.png"
        ),
        "boundary_growth": _draw_growth(
            growth, out_dir / "boundary_growth.png"
        ),
    }
    for name, figure in figures.items():
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        logger.image(
            np.asarray(canvas.buffer_rgba())[..., :3],
            step=len(kept),
            name=name,
        )


def _has_outputs(trial: Trial, outputs: Sequence[str]) -> bool:
    """Check that a trial has finite values for both outputs."""
    values = [trial.scores.get(o) for o in outputs]
    return all(isinstance(v, int | float) and math.isfinite(v) for v in values)


def _growth_row(points: np.ndarray, n: int) -> _GrowthRow:
    """Compute boundary statistics for the first ``n`` outcomes.

    Args:
        points: The first ``n`` outcomes.
        n: Their count.

    Returns:
        Boundary statistics, with zero vertices and area for collinear data.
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
) -> Figure:
    """Plot outcomes by trial order with the initial and final boundaries."""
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
    return figure


def _draw_growth(growth: list[_GrowthRow], path: Path) -> Figure:
    """Plot estimated boundary area against valid trial count."""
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
    return figure


def _circumradii(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Compute triangle circumradii with a positive floor on triangle area."""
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
    """Build adjacency from edges belonging to exactly one retained triangle."""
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
    """Check whether the boundary graph forms exactly one cycle."""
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
    """Order vertices along a closed loop, starting at the smallest index."""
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
    """Find the smallest alpha that passes the boundary checks.

    Add triangles in order of circumradius, processing ties together.
    Track vertex degrees and hull coverage incrementally. Rebuild the
    boundary and check connectivity only when all boundary vertices have
    degree two and all hull vertices are present. This avoids rebuilding
    the boundary for every candidate radius.

    Args:
        triangles: The triangulation.
        radii: Each triangle's circumradius.
        hull: The convex hull's points.
        n_points: Number of input points.

    Returns:
        ``(alpha, adjacency)``, or ``None`` if no candidate passes.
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
                # An edge is on the boundary until a second triangle uses it.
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

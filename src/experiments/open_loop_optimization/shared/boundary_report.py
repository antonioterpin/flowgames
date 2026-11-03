"""Export two-output search results as tables and plots."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TypedDict

import goggles as gg
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from experiments.open_loop_optimization.shared.solvers.base import Trial
from flowgames.geometry.boundary import Boundary, find_boundary


class _GrowthRow(TypedDict):
    """Boundary statistics for the first ``n`` valid trials."""

    n: int
    boundary_points: int
    boundary_area: float
    alpha: float
    trusted: bool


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
        trials: The search's trials, in the order measured.
        outputs: The two outputs, as named in each trial's scores.
        out_dir: Where the files are written.
        start_size: Number of initial evaluations used for comparison.
        logger: Goggles destination for metrics, tables and figures.
            Handlers remain owned by the caller.

    Raises:
        ValueError: If outputs are not two distinct names, or the valid
            measurements cannot form a two-dimensional boundary.
    """
    if len(outputs) != 2 or len(set(outputs)) != 2:
        raise ValueError("The plotted report requires two distinct outputs.")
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
        "boundary_area": boundary.volume,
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

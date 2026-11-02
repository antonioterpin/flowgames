"""Tests for boundary estimation and reporting.

Known square and half-ring geometries check vertex order, enclosed area
and concavity. Additional tests cover invalid inputs, boundary checks,
CSV contents and plot generation.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest

from experiments.open_loop_optimization.shared.boundary import (
    find_boundary,
    polygon_area,
    write_boundary_report,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial


def test_boundary_reports_use_the_supplied_logger(tmp_path: Path) -> None:
    """Tables, area statistics and figures reach the caller's logger."""
    logger = MagicMock(spec=gg.GogglesLogger)
    trials = _trials(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    write_boundary_report(
        trials=trials,
        outputs=["lift_mn", "drag_mn"],
        out_dir=tmp_path,
        start_size=3,
        logger=logger,
    )
    artifacts = {
        c.kwargs["name"]: c.args[0] for c in logger.artifact.call_args_list
    }
    assert {t["trial_id"] for t in artifacts["boundary"]} == {
        t.trial_id for t in trials
    }, "Boundary trials"
    assert artifacts["boundary_growth"][-1]["boundary_area"] == pytest.approx(
        1
    ), "Reported area"
    assert {c.kwargs["name"] for c in logger.image.call_args_list} == {
        "boundary",
        "boundary_growth",
    }, "Report images"
    assert all(
        c.args[0].shape[-1] == 3 for c in logger.image.call_args_list
    ), "RGB image data"
    assert logger.dictionary.call_args.kwargs["step"] == len(
        trials
    ), "Final trial count"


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


def _trials(points: np.ndarray) -> list[Trial]:
    """One trial per point, the outputs under the foil's names."""
    return [
        Trial(
            trial_id=f"beacon_{i:04d}",
            params={"joint_1": float(i), "joint_2": -float(i)},
            scores={"lift_mn": float(lift), "drag_mn": float(drag)},
        )
        for i, (lift, drag) in enumerate(points)
    ]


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
            "one line",
        ),
        (np.zeros((5, 3)), "two outputs"),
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


# --------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------- #
def test_the_report_lists_the_boundary_trials_in_loop_order(
    tmp_path: Path,
) -> None:
    """boundary.csv: each boundary trial, its outputs and its parameters."""
    points = _grid_square()
    trials = _trials(points)

    write_boundary_report(
        trials=trials,
        outputs=["lift_mn", "drag_mn"],
        out_dir=tmp_path,
        start_size=10,
    )

    with (tmp_path / "boundary.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = find_boundary(points).indices
    assert [r["trial_id"] for r in rows] == [
        f"beacon_{i:04d}" for i in expected
    ], "The rows must be the boundary trials, in loop order"
    assert list(rows[0]) == [
        "boundary_order",
        "trial_id",
        "lift_mn",
        "drag_mn",
        "joint_1",
        "joint_2",
    ], f"Unexpected columns {list(rows[0])}"
    first = trials[expected[0]]
    assert (
        float(rows[0]["joint_1"]) == first.params["joint_1"]
    ), "Each row carries its trial's parameters"


def test_the_report_tracks_the_boundary_as_trials_arrive(
    tmp_path: Path,
) -> None:
    """boundary_growth.csv: one row per count of trials, from 3."""
    points = _grid_square()

    write_boundary_report(
        trials=_trials(points),
        outputs=["lift_mn", "drag_mn"],
        out_dir=tmp_path,
        start_size=10,
    )

    with (tmp_path / "boundary_growth.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["n"]) for r in rows] == list(
        range(3, len(points) + 1)
    ), "One row per trial count from 3"
    assert float(rows[-1]["boundary_area"]) == pytest.approx(
        1.0
    ), "The last row must include all valid outcomes"
    assert set(rows[0]) == {
        "n",
        "boundary_points",
        "boundary_area",
        "alpha",
        "trusted",
    }, f"Unexpected columns {set(rows[0])}"


def test_the_report_draws_the_cloud_and_its_growth(tmp_path: Path) -> None:
    """boundary.png and boundary_growth.png, both written."""
    write_boundary_report(
        trials=_trials(_half_ring()),
        outputs=["lift_mn", "drag_mn"],
        out_dir=tmp_path,
        start_size=40,
    )

    for name in ("boundary.png", "boundary_growth.png"):
        assert (tmp_path / name).stat().st_size > 1000, f"{name} must be drawn"


def test_trials_without_both_outputs_are_left_out_of_the_report(
    tmp_path: Path,
) -> None:
    """Exclude evaluations missing either output from the boundary report."""
    trials = _trials(_grid_square())
    trials[0] = Trial(
        trial_id="beacon_0000", params=trials[0].params, scores={"lift_mn": 1.0}
    )

    write_boundary_report(
        trials=trials,
        outputs=["lift_mn", "drag_mn"],
        out_dir=tmp_path,
        start_size=10,
    )

    with (tmp_path / "boundary.csv").open() as f:
        ids = [r["trial_id"] for r in csv.DictReader(f)]
    assert (
        "beacon_0000" not in ids
    ), "Trials missing drag must be excluded from the boundary"

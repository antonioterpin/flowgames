"""Tests for boundary report artifacts and statistics."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest

from experiments.open_loop_optimization.shared.boundary_report import (
    log_boundary_report,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial
from flowgames.geometry.boundary import find_boundary


@pytest.mark.parametrize(
    "outputs", [["lift"], ["lift", "lift"], ["x", "y", "z"]]
)
def test_reports_require_two_distinct_outputs(
    tmp_path: Path, outputs: list[str]
) -> None:
    """The report validates dimensions before emitting measurements."""
    with pytest.raises(ValueError, match="two distinct outputs"):
        log_boundary_report(trials=[], outputs=outputs)
    assert not list(tmp_path.iterdir()), "Invalid reports must not write files"


def test_boundary_reports_use_the_supplied_logger(tmp_path: Path) -> None:
    """Boundary trials and scalar area statistics reach the supplied logger."""
    logger = MagicMock(spec=gg.GogglesLogger)
    trials = _trials(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    log_boundary_report(
        trials=trials,
        outputs=["lift_mn", "drag_mn"],
        logger=logger,
    )
    artifacts = {
        c.kwargs["name"]: c.args[0] for c in logger.artifact.call_args_list
    }
    assert {t["trial_id"] for t in artifacts["boundary"]} == {
        t.trial_id for t in trials
    }, "Boundary trials"
    area = [
        call
        for call in logger.scalar.call_args_list
        if call.args[0] == "boundary/area"
    ]
    assert area[-1].args[1] == pytest.approx(1), "Report the final area"
    assert area[-1].kwargs["step"] == len(trials), "Use the valid trial count"


def _grid_square() -> np.ndarray:
    """An 11 x 11 grid filling the unit square."""
    axis = np.linspace(0.0, 1.0, 11)
    return np.array([[x, y] for x in axis for y in axis])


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
# The report
# --------------------------------------------------------------------- #
def test_the_report_lists_the_boundary_trials_in_loop_order(
    tmp_path: Path,
) -> None:
    """Log each boundary trial, its outputs and its parameters."""
    logger = MagicMock(spec=gg.GogglesLogger)
    points = _grid_square()
    trials = _trials(points)

    log_boundary_report(
        trials=trials,
        outputs=["lift_mn", "drag_mn"],
        logger=logger,
    )

    rows = logger.artifact.call_args_list[0].args[0]
    expected = find_boundary(points).indices
    assert [r["trial_id"] for r in rows] == [
        f"beacon_{i:04d}" for i in expected
    ], "The rows must be the boundary trials, in loop order"
    first = trials[expected[0]]
    assert (
        float(rows[0]["params"]["joint_1"]) == first.params["joint_1"]
    ), "Each row carries its trial's parameters"


def test_the_report_tracks_the_boundary_as_trials_arrive(
    tmp_path: Path,
) -> None:
    """Log scalar growth metrics at each valid trial count."""
    logger = MagicMock(spec=gg.GogglesLogger)
    points = _grid_square()

    log_boundary_report(
        trials=_trials(points),
        outputs=["lift_mn", "drag_mn"],
        logger=logger,
    )

    area = [
        call
        for call in logger.scalar.call_args_list
        if call.args[0] == "boundary/area"
    ]
    assert [call.kwargs["step"] for call in area] == list(
        range(3, len(points) + 1)
    ), "Keep every valid prefix's trial step"
    assert area[-1].args[1] == pytest.approx(1.0), "Include all valid outcomes"
    assert area[0].args[1] == 0.0, "Collinear prefixes have zero area"
    assert {call.args[0] for call in logger.scalar.call_args_list} == {
        "boundary/points",
        "boundary/area",
        "boundary/alpha",
        "boundary/trusted",
    }, "Expose geometry as independently queryable scalars"
    assert [call.kwargs["name"] for call in logger.artifact.call_args_list] == [
        "boundary"
    ], "Only the boundary trial set needs an artifact"


def test_trials_without_both_outputs_are_left_out_of_the_report(
    tmp_path: Path,
) -> None:
    """Exclude evaluations missing either output from the boundary report."""
    logger = MagicMock(spec=gg.GogglesLogger)
    trials = _trials(_grid_square())
    trials[0] = Trial(
        trial_id="beacon_0000", params=trials[0].params, scores={"lift_mn": 1.0}
    )

    log_boundary_report(
        trials=trials,
        outputs=["lift_mn", "drag_mn"],
        logger=logger,
    )

    ids = [r["trial_id"] for r in logger.artifact.call_args_list[0].args[0]]
    assert (
        "beacon_0000" not in ids
    ), "Trials missing drag must be excluded from the boundary"

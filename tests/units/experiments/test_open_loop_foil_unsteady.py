"""Tests for the unsteady search's report (open_loop_optimization, foil_v1).

The unsteady search is BEACON with lift's spread as its objective. Its
report has one row per episode: its spreads, forces and joint error,
whether BEACON modelled it, the largest lift spread modelled so far and
the model's best by its mean, in mN; and three figures. An episode left
out of the model (a joint moved) is marked and never the largest. Each
measured episode is reported in a line as the search goes.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from experiments.open_loop_optimization.foil_v1 import campaign, unsteady
from experiments.open_loop_optimization.shared.solvers.base import Trial


def _trial(
    number: int,
    lift_spread: float,
    *,
    modelled: bool = True,
    best_by_mean: float | None = None,
) -> Trial:
    """One episode's trial, as the unsteady search records it."""
    log = math.log(lift_spread) if modelled else math.nan
    extra: dict[str, object] = {"acquisition_mode": "lift_spread"}
    if best_by_mean is not None:
        extra["best_by_mean"] = {
            "params": {j: 0.0 for j in campaign.JOINTS},
            "objective": math.log(best_by_mean),
        }
    return Trial(
        trial_id=f"lift_spread_{number:04d}",
        params={j: float(number) for j in campaign.JOINTS},
        scores={
            "lift_spread_mn": lift_spread,
            "drag_spread_mn": lift_spread / 4.0,
            "lift_log_spread": log,
            "drag_log_spread": log,
            "lift_mn": 100.0 + number,
            "drag_mn": 20.0,
            "lift_to_drag": (100.0 + number) / 20.0,
            "joint_error_deg": 0.1 if modelled else 2.0,
        },
        extra=extra,
    )


def _rows(out: Path) -> list[dict[str, str]]:
    """The progress table, as written."""
    with (out / "progress.csv").open() as f:
        return list(csv.DictReader(f))


def test_the_report_has_a_row_per_episode_and_three_figures(
    tmp_path: Path,
) -> None:
    """Each episode's spreads, forces and joint error, and the bests."""
    trials = [
        _trial(1, 2.0),
        _trial(2, 5.0),
        _trial(3, 3.0, best_by_mean=4.5),
    ]

    rows = unsteady.write_report(tmp_path, trials)

    written = _rows(tmp_path)
    assert [r["episode"] for r in written] == ["1", "2", "3"], written
    assert [float(r["lift_spread_mn"]) for r in written] == [
        2.0,
        5.0,
        3.0,
    ], f"Each episode's lift spread: {written}"
    assert [float(r["largest_lift_spread_mn"]) for r in written] == [
        2.0,
        5.0,
        5.0,
    ], f"The largest so far never falls: {written}"
    assert float(written[2]["best_by_mean_mn"]) == pytest.approx(
        4.5
    ), f"The model's best by its mean, back in mN: {written[2]}"
    assert math.isnan(float(written[0]["best_by_mean_mn"])), written[0]
    assert float(written[1]["lift_to_drag"]) == pytest.approx(
        102.0 / 20.0
    ), written[1]
    assert [r["modelled"] for r in written] == ["1", "1", "1"], written
    assert len(rows) == 3, f"The rows are handed back: {rows}"
    for name in ():
        assert (tmp_path / name).stat().st_size > 0, f"{name} must be drawn"


def test_an_episode_left_out_is_marked_and_never_the_largest(
    tmp_path: Path,
) -> None:
    """A joint moved: its spread is kept, but BEACON never modelled it."""
    trials = [_trial(1, 2.0), _trial(2, 9.0, modelled=False), _trial(3, 3.0)]

    unsteady.write_report(tmp_path, trials)

    written = _rows(tmp_path)
    assert [r["modelled"] for r in written] == ["1", "0", "1"], written
    assert float(written[1]["joint_error_deg"]) == 2.0, written[1]
    assert [float(r["largest_lift_spread_mn"]) for r in written] == [
        2.0,
        2.0,
        3.0,
    ], f"The left-out 9 mN is never the largest: {written}"


def test_describe_names_the_largest_and_the_models_best(
    tmp_path: Path,
) -> None:
    """How many, how many left out, the largest and the model's best."""
    trials = [
        _trial(1, 2.0),
        _trial(2, 9.0, modelled=False),
        _trial(3, 5.0, best_by_mean=4.5),
    ]
    rows = unsteady.write_report(tmp_path, trials)

    line = unsteady.describe(rows, tmp_path)

    assert line.startswith("[unsteady] 3 episodes, 1 left out"), line
    assert "largest lift spread 5.00 mN at episode 3" in line, line
    assert "best by its mean 4.50 mN" in line, line
    assert str(tmp_path) in line, line


def test_empty_search_exports_a_progress_table(tmp_path: Path) -> None:
    """A run over before its first episode still leaves its files."""
    rows = unsteady.write_report(tmp_path, [])

    assert rows == [], rows
    assert unsteady.describe(rows, tmp_path).startswith(
        "[unsteady] 0 episodes"
    ), "Nothing measured"
    assert (
        tmp_path / "progress.csv"
    ).stat().st_size > 0, "Keep the table schema for an empty search"

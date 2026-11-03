"""Objective reports use completed force measurements from either backend."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from experiments.open_loop_optimization.foil_v1 import ldmax
from experiments.open_loop_optimization.shared.solvers.base import Trial


def test_objective_report_keeps_failed_trials_without_selecting_them(
    tmp_path: Path,
) -> None:
    """Keep trial order, drag flooring and the best finite measurement."""
    trials = [
        Trial("first", {}, {"lift_mn": 10.0, "drag_mn": 2.0}, {}),
        Trial("failed", {}, {}, {}),
        Trial("best", {}, {"lift_mn": 6.0, "drag_mn": 0.2}, {}),
        Trial(
            "last",
            {},
            {"lift_mn": 8.0, "drag_mn": 4.0},
            {"best_by_mean": {"objective": 5.5}},
        ),
    ]
    rows = ldmax.write_report(tmp_path, trials)
    with (tmp_path / "progress.csv").open() as stream:
        exported = list(csv.DictReader(stream))
    assert [row["trial_id"] for row in exported] == [
        t.trial_id for t in trials
    ], "Keep all trial IDs"
    assert [row["best_lift_to_drag"] for row in rows] == [
        5.0,
        5.0,
        6.0,
        6.0,
    ], "Only finite scores can improve the result"
    assert np.isnan(
        rows[1]["lift_to_drag"]
    ), "Missing measurements remain missing"
    assert float(exported[-1]["best_by_mean"]) == pytest.approx(
        5.5
    ), "Preserve the solver's posterior estimate"
    assert "best L/D 6.00 at pose 3" in ldmax.describe(
        rows, tmp_path
    ), "Report the best measured pose"
    for name in ("ldmax_progress.png", "ldmax_forces.png"):
        assert (tmp_path / name).stat().st_size > 0, "Export each report figure"


def test_an_interrupted_search_without_measurements_has_no_best_pose(
    tmp_path: Path,
) -> None:
    """An empty report must not invent an optimum."""
    rows = ldmax.write_report(tmp_path, [])
    assert rows == [], "No completed measurements"
    assert "best L/D" not in ldmax.describe(
        rows, tmp_path
    ), "No optimum is available"

"""Objective reports use completed force measurements from either backend."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from experiments.open_loop_optimization.foil_v1 import ldmax
from experiments.open_loop_optimization.shared.solvers.base import Trial


def test_objective_report_keeps_failed_trials_without_selecting_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    logger = MagicMock()
    monkeypatch.setattr(ldmax, "logger", logger)
    rows = ldmax.log_report(trials)
    exported = logger.artifact.call_args.args[0]
    assert not list(tmp_path.iterdir()), "Goggles owns persistence"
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


def test_an_interrupted_search_without_measurements_has_no_best_pose(
    tmp_path: Path,
) -> None:
    """An empty report must not invent an optimum."""
    rows = ldmax.log_report([])
    assert rows == [], "No completed measurements"
    assert "best L/D" not in ldmax.describe(
        rows, tmp_path
    ), "No optimum is available"

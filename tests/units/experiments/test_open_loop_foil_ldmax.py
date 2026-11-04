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
    ldmax.log_report(trials)
    metrics = {}
    for call in logger.scalar.call_args_list:
        metrics.setdefault(call.args[0], []).append(call.args[1])
    assert metrics["objective/best_lift_to_drag"] == [
        5.0,
        5.0,
        6.0,
        6.0,
    ], "Only finite scores improve the best"
    assert np.isnan(
        metrics["objective/lift_to_drag"][1]
    ), "Missing measurements remain missing"
    assert metrics["objective/best_by_mean"][-1] == pytest.approx(
        5.5
    ), "Preserve the posterior estimate"
    assert "best L/D 6.00 at pose 3" in ldmax.describe(
        trials, tmp_path
    ), "Describe the best measured pose"
    assert {call.kwargs["step"] for call in logger.scalar.call_args_list} == {
        1,
        2,
        3,
        4,
    }, "Preserve trial alignment"
    logger.artifact.assert_not_called()


def test_an_interrupted_search_without_measurements_has_no_best_pose(
    tmp_path: Path,
) -> None:
    """An empty report must not invent an optimum."""
    assert "best L/D" not in ldmax.describe(
        [], tmp_path
    ), "No optimum is available"

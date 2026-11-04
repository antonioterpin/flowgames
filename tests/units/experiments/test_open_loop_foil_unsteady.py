"""Search metrics retain trial steps and exclude rejected candidates."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from experiments.open_loop_optimization.foil_v1 import (
    config as foil_config,
)
from experiments.open_loop_optimization.foil_v1 import (
    unsteady,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial


def _trial(
    number: int,
    lift_spread: float,
    *,
    modelled: bool = True,
    best_by_mean: float | None = None,
) -> Trial:
    """One episode's trial, as the unsteady search records it."""
    log = np.log(lift_spread) if modelled else np.nan
    extra: dict[str, object] = {"acquisition_mode": "lift_spread"}
    if best_by_mean is not None:
        extra["best_by_mean"] = {
            "params": {j: 0.0 for j in foil_config.JOINTS},
            "objective": np.log(best_by_mean),
        }
    return Trial(
        trial_id=f"lift_spread_{number:04d}",
        params={j: float(number) for j in foil_config.JOINTS},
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


@pytest.fixture
def logger(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Capture progress artifacts without starting a logging host."""
    logger = MagicMock()
    monkeypatch.setattr(unsteady, "logger", logger)
    return logger


def _values(logger: MagicMock, name: str) -> list[float]:
    """Collect one metric in trial order."""
    return [
        call.args[1]
        for call in logger.scalar.call_args_list
        if call.args[0] == f"spread/{name}"
    ]


def test_progress_uses_scalar_metrics_at_each_trial_step(
    logger: MagicMock,
) -> None:
    """Every trial retains its measured scores and posterior estimate."""
    unsteady.log_report(
        [_trial(1, 2.0), _trial(2, 5.0), _trial(3, 3.0, best_by_mean=4.5)]
    )
    assert _values(logger, "lift_spread_mn") == [
        2.0,
        5.0,
        3.0,
    ], "Keep each measured spread"
    assert _values(logger, "largest_lift_spread_mn") == [
        2.0,
        5.0,
        5.0,
    ], "Best measured spread cannot fall"
    assert _values(logger, "best_by_mean_mn")[-1] == pytest.approx(
        4.5
    ), "Convert the posterior log spread back to mN"
    assert np.isnan(
        _values(logger, "best_by_mean_mn")[0]
    ), "Missing estimates remain missing"
    assert {call.kwargs["step"] for call in logger.scalar.call_args_list} == {
        1,
        2,
        3,
    }, "Align all metrics with their trial"
    logger.artifact.assert_not_called()


def test_rejected_trials_cannot_improve_the_best(logger: MagicMock) -> None:
    """Retain rejection diagnostics without selecting an excluded trial."""
    unsteady.log_report(
        [_trial(1, 2.0), _trial(2, 9.0, modelled=False), _trial(3, 3.0)]
    )
    assert _values(logger, "modelled") == [1, 0, 1], "Mark model exclusion"
    assert (
        _values(logger, "joint_error_deg")[1] == 2.0
    ), "Retain the rejection reason"
    assert _values(logger, "largest_lift_spread_mn") == [
        2.0,
        2.0,
        3.0,
    ], "An excluded spread cannot become the optimum"


def test_describe_names_the_largest_and_the_models_best(tmp_path: Path) -> None:
    """Summarize measured trials without constructing a second record format."""
    trials = [
        _trial(1, 2.0),
        _trial(2, 9.0, modelled=False),
        _trial(3, 5.0, best_by_mean=4.5),
    ]
    line = unsteady.describe(trials, tmp_path)
    assert line.startswith(
        "[unsteady] 3 episodes, 1 left out"
    ), "Report trial and rejection counts"
    assert (
        "largest lift spread 5.00 mN at episode 3" in line
    ), "Select the best eligible trial"
    assert "best by its mean 4.50 mN" in line, "Report the posterior estimate"
    assert str(tmp_path) in line, "Identify the run directory"


def test_empty_search_has_no_metrics(tmp_path: Path, logger: MagicMock) -> None:
    """An interrupted search must not invent a measurement or optimum."""
    unsteady.log_report([])
    logger.scalar.assert_not_called()
    assert unsteady.describe([], tmp_path).startswith(
        "[unsteady] 0 episodes"
    ), "Report that no trials completed"

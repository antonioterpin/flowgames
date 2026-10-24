"""Tests for the BEACON solver (open_loop_optimization, shared solvers).

BEACON measures a Latin-hypercube start, then, one point at a time, fits
a two-output Gaussian process to everything measured, draws one Thompson
sample of both outputs over a pool of random grid points, and measures
the point whose sampled outcome lies farthest from its nearest measured
outcomes. These tests run it on a toy evaluator with a known output
region: two parameters ``a`` and ``b`` in [-1, 1] give the outputs
``a + b`` and ``a - b``, so every outcome lies in a square of area 8.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("gpytorch", reason="Requires the beacon extra")

from scipy.spatial import ConvexHull

from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
    BeaconSolverConfig,
    novelty_score,
)

_OUTPUTS = ["lift_mn", "drag_mn"]
_SQUARE_AREA = 8.0
_STEP = 0.1


def _config(tmp_path: Path, **overrides: Any) -> BeaconSolverConfig:
    """A small, fast campaign on the toy square, unless overridden."""
    settings: dict[str, Any] = {
        "params": {
            "a": {"low": -1.0, "high": 1.0},
            "b": {"low": -1.0, "high": 1.0},
        },
        "outputs": _OUTPUTS,
        "artifacts_dir": tmp_path,
        "budget": 24,
        "init_size": 8,
        "candidate_pool_size": 300,
        "novelty_k": 3,
        "gp_n_iter": 30,
        "grid_step": _STEP,
        "seed": 0,
    }
    settings.update(overrides)
    return BeaconSolverConfig(**settings)


def _square(params: dict[str, Any]) -> dict[str, float]:
    """The toy evaluator: (a + b, a - b)."""
    a, b = float(params["a"]), float(params["b"])
    return {"lift_mn": a + b, "drag_mn": a - b}


def _outcomes(trials: list[Any]) -> np.ndarray:
    """Every trial's two outputs, shape (n, 2)."""
    return np.array([[t.scores[o] for o in _OUTPUTS] for t in trials])


def _hull_area(points: np.ndarray) -> float:
    """The area of the convex hull around ``points``."""
    return float(ConvexHull(points).volume)


# --------------------------------------------------------------------- #
# The campaign
# --------------------------------------------------------------------- #
def test_the_campaign_starts_with_a_latin_hypercube(tmp_path: Path) -> None:
    """init_size points, one per stratum of every parameter, then BEACON.

    Snapping to the grid moves a point by at most half a step and keeps
    their order, so the i-th smallest value lies in the i-th stratum, give
    or take half a step.
    """
    trials = BeaconSolver(_config(tmp_path, budget=8)).run(_square).trials

    modes = [t.extra["acquisition_mode"] for t in trials]
    assert modes == ["init"] * 8, f"The start is 8 init trials, got {modes}"
    edges = np.linspace(-1.0, 1.0, 9)
    for name in ("a", "b"):
        values = np.sort([t.params[name] for t in trials])
        within = (values >= edges[:-1] - _STEP / 2 - 1e-9) & (
            values <= edges[1:] + _STEP / 2 + 1e-9
        )
        assert within.all(), (
            f"A Latin hypercube puts one point in each of 8 strata of "
            f"{name}, got {values.tolist()}"
        )


def test_every_point_is_on_the_grid_in_the_box_and_measured_once(
    tmp_path: Path,
) -> None:
    """Points snap to the grid step, stay in bounds and never repeat."""
    trials = BeaconSolver(_config(tmp_path)).run(_square).trials

    assert len(trials) == 24, f"The campaign spends its budget, got {trials}"
    poses = np.array([[t.params["a"], t.params["b"]] for t in trials])
    assert np.all(np.abs(poses) <= 1.0 + 1e-9), "Every point stays in the box"
    on_grid = np.abs(poses / _STEP - np.round(poses / _STEP))
    assert np.all(on_grid < 1e-9), f"Every point is on the grid, got {poses}"
    keys = {tuple(np.round(p / _STEP).astype(int)) for p in poses}
    assert len(keys) == len(trials), "No point is measured twice"
    assert all(
        t.extra["acquisition_mode"] == "novelty" for t in trials[8:]
    ), "After the start, every point is BEACON's novelty pick"


def test_beacon_fills_the_output_space_beyond_its_start_and_chance(
    tmp_path: Path,
) -> None:
    """Its picks reach the square's corners, more than random points do."""
    config = _config(tmp_path)
    trials = BeaconSolver(config).run(_square).trials
    start = _hull_area(_outcomes(trials[:8]))
    filled = _hull_area(_outcomes(trials))

    rng = np.random.default_rng(0)
    grid = np.round(np.arange(-1.0, 1.0 + 1e-9, _STEP), 10)
    random_poses = rng.choice(grid, size=(24, 2))
    chance = _hull_area(
        np.column_stack(
            [random_poses.sum(axis=1), random_poses[:, 0] - random_poses[:, 1]]
        )
    )

    assert filled >= 0.9 * _SQUARE_AREA, (
        f"BEACON must cover most of the square ({_SQUARE_AREA}), got "
        f"{filled:.2f}"
    )
    assert filled > start, f"BEACON must grow its start's {start:.2f}"
    assert filled > chance, f"BEACON must beat random points' {chance:.2f}"


def test_a_seed_repeats_its_campaign_and_another_seed_does_not(
    tmp_path: Path,
) -> None:
    """The start, the fits, the pools and the samples all follow the seed."""

    def poses(seed: int) -> list[tuple[float, float]]:
        trials = BeaconSolver(_config(tmp_path, seed=seed)).run(_square).trials
        return [(t.params["a"], t.params["b"]) for t in trials]

    assert poses(3) == poses(3), "One seed must give one campaign"
    assert poses(3) != poses(4), "Another seed must give another campaign"


def test_inadmissible_points_are_never_measured(tmp_path: Path) -> None:
    """The admissible filter holds for the start and every pick."""

    def below_the_diagonal(poses: np.ndarray) -> np.ndarray:
        return poses[:, 0] + poses[:, 1] <= 0.5

    solver = BeaconSolver(_config(tmp_path), admissible=below_the_diagonal)
    trials = solver.run(_square).trials

    assert all(
        t.params["a"] + t.params["b"] <= 0.5 + 1e-9 for t in trials
    ), "No inadmissible point may be measured"


def test_a_failed_measurement_is_kept_out_of_the_model(tmp_path: Path) -> None:
    """A point without both outputs is recorded, barred and not refit."""
    failed: list[tuple[float, float]] = []

    def flaky(params: dict[str, Any]) -> dict[str, float]:
        if len(failed) < 2 and params["a"] > 0:
            failed.append((params["a"], params["b"]))
            return {"lift_mn": math.nan}
        return _square(params)

    trials = BeaconSolver(_config(tmp_path)).run(flaky).trials

    assert len(failed) == 2, f"Two measurements fail, got {failed}"
    assert len(trials) == 24, "A failed point still spends its budget"
    poses = [(t.params["a"], t.params["b"]) for t in trials]
    assert all(
        poses.count(p) == 1 for p in failed
    ), "A failed point is never measured again"


def test_the_campaign_stops_when_no_point_is_left(tmp_path: Path) -> None:
    """A budget beyond the grid ends once every grid point is measured."""
    config = _config(
        tmp_path,
        params={"a": {"low": 0.0, "high": 0.3}, "b": {"low": 0.0, "high": 0.2}},
        budget=50,
        init_size=4,
    )

    trials = BeaconSolver(config).run(_square).trials

    assert len(trials) == 4 * 3, f"The 12 grid points, once each, got {trials}"


def test_every_trial_is_written_to_trials_jsonl(tmp_path: Path) -> None:
    """One {trial_id, params, scores, extra} line per trial, in order."""
    result = BeaconSolver(_config(tmp_path, budget=10)).run(_square)

    lines = (tmp_path / "trials.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["trial_id"] for r in records] == [
        f"beacon_{i:04d}" for i in range(10)
    ], f"Trials are numbered in order, got {[r['trial_id'] for r in records]}"
    assert (
        records[-1]["scores"] == result.trials[-1].scores
    ), "The file must hold the scores the solver returned"
    assert set(records[-1]["extra"]) >= {
        "acquisition_mode",
        "acquisition",
        "predicted",
        "n_candidates",
    }, f"A pick records why it was chosen, got {records[-1]['extra']}"
    assert (
        result.artifacts_dir == tmp_path
    ), f"The result must name its artifacts folder, got {result.artifacts_dir}"
    assert result.objective_value is None, "BEACON fills; it has no optimum"


# --------------------------------------------------------------------- #
# The novelty score
# --------------------------------------------------------------------- #
def test_novelty_is_the_mean_distance_to_the_k_nearest_outcomes() -> None:
    """Each output is divided by its spread before the distances."""
    sampled = np.array([[0.0, 0.0], [4.0, 0.0]])
    archive = np.array([[1.0, 0.0], [0.0, 2.0], [10.0, 10.0]])
    spread = np.array([1.0, 2.0])

    scores = novelty_score(sampled, archive, spread, k=2)

    # In spread units the archive is (1, 0), (0, 1), (10, 5).
    expected_first = (1.0 + 1.0) / 2
    expected_second = (3.0 + math.hypot(4.0, 1.0)) / 2
    assert scores == pytest.approx(
        [expected_first, expected_second]
    ), f"Expected {[expected_first, expected_second]}, got {scores}"


# --------------------------------------------------------------------- #
# The config
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"init_size": 1}, "init_size"),
        ({"init_size": 30}, "init_size"),
        ({"outputs": ["lift_mn"]}, "two outputs"),
        ({"novelty_k": 0}, "novelty_k"),
        ({"params": {"a": {"low": -1.0, "high": 1.05}}}, "grid step"),
        ({"params": {"a": {"low": 1.0, "high": -1.0}}}, "low"),
    ],
    ids=[
        "init-small",
        "init-past-budget",
        "one-output",
        "k",
        "off-grid",
        "box",
    ],
)
def test_a_config_beacon_cannot_run_is_refused(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    """Refused before any point is measured."""
    with pytest.raises(ValueError, match=match):
        _config(tmp_path, **overrides)


def test_every_value_is_the_grids_own_number(tmp_path: Path) -> None:
    """0.2, not 0.20000000000000018: what is commanded and logged is exact.

    Grid values built as low + k * step carry float error; each value
    handed to the evaluator is the grid value rounded to 10 decimals.
    """
    config = _config(
        tmp_path,
        params={
            "a": {"low": -5.0, "high": 5.0},
            "b": {"low": -5.0, "high": 5.0},
        },
        grid_step=0.2,
        budget=12,
        init_size=6,
    )

    trials = BeaconSolver(config).run(_square).trials

    values = [v for t in trials for v in t.params.values()]
    assert all(
        v == round(v, 10) for v in values
    ), f"Every value must be its grid number, got {values}"

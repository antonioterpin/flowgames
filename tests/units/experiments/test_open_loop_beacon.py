"""Tests for BEACON sampling, model fitting and novelty scoring.

The evaluator maps parameters ``a`` and ``b`` in [-1, 1] to ``a + b``
and ``a - b``, giving a known output region with area 8. Tests compare
BEACON coverage with the initial sample and a random search, and check
grid constraints, reproducibility, logging and posterior sampling. Scalar
and higher-dimensional cases check independent input and output dimensions.

"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from scipy.spatial import ConvexHull

from experiments.open_loop_optimization.shared.runner import run_solver
from experiments.open_loop_optimization.shared.solvers import beacon
from experiments.open_loop_optimization.shared.solvers._io import read_trials
from experiments.open_loop_optimization.shared.solvers.base import Trial
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconNumerics,
    BeaconSolver,
    BeaconSolverConfig,
    _denoised,
    _Fit,
    _fit,
    _thompson_sample,
    novelty_score,
)

pytestmark = pytest.mark.usefixtures("trial_storage")


_OUTPUTS = ["lift_mn", "drag_mn"]
_SQUARE_AREA = 8.0
_STEP = 0.1


def _config(tmp_path: Path, **overrides: Any) -> BeaconSolverConfig:
    """Build a small solver configuration for the square evaluator."""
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


@pytest.mark.parametrize(
    "outputs", [["drag_mn"], ["lift_mn", "drag_mn", "torque_mnm"]]
)
def test_beacon_preset_uses_the_standard_solver_group(
    outputs: list[str],
) -> None:
    """The existing entry point accepts a BEACON solver configuration."""
    with initialize_config_dir(
        config_dir=str(Path(beacon.__file__).parents[2] / "setup_v1/configs"),
        version_base=None,
    ):
        config = compose(
            config_name="config",
            overrides=[
                "solver=beacon",
                "solver.params={x:{low:0,high:1}}",
                f"solver.outputs={json.dumps(outputs)}",
            ],
        )
    assert config.solver.name == "beacon", "Standard solver selection"
    assert config.solver.outputs == outputs, "Named evaluator outputs"
    assert config.solver.params.x.high == 1, "Parameter bounds"


@pytest.mark.parametrize("outputs", [["drag_mn"], _OUTPUTS])
def test_beacon_runs_through_the_shared_dispatcher(
    tmp_path: Path, outputs: list[str]
) -> None:
    """Registered BEACON uses the same evaluator contract as other solvers."""
    cfg = OmegaConf.create(
        {
            "solver": {
                "name": "beacon",
                "params": {
                    "a": {"low": -1, "high": 1},
                    "b": {"low": -1, "high": 1},
                },
                "outputs": outputs,
                "init_size": 4,
                "budget": 5,
                "candidate_pool_size": 20,
                "gp_n_iter": 3,
                "numerics": {"fit_bucket": 4, "pool_bucket": 4},
            }
        }
    )
    result = run_solver(
        cfg,
        artifacts_dir_for=lambda **_: tmp_path,
        make_evaluator=lambda **_: _square,
    )
    records = [asdict(trial) for trial in read_trials(tmp_path)]
    assert result is None, "Novelty search has no scalar objective optimum"
    assert (
        len(records) == 5
    ), "The dispatcher must execute the configured budget"
    assert all(
        r["scores"] == _square(r["params"]) for r in records
    ), "Evaluator results"


def test_trial_metrics_and_records_use_the_supplied_logger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trial logging leaves handler configuration to the caller."""
    logger = MagicMock(spec=gg.GogglesLogger)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The solver must not change the logging lifecycle")

    monkeypatch.setattr(gg, "attach", unexpected)
    monkeypatch.setattr(gg, "finish", unexpected)
    monkeypatch.setattr(gg, "get_logger", unexpected)
    result = BeaconSolver(
        _config(tmp_path, budget=4, init_size=4), logger=logger
    ).run(_square)
    artifacts = logger.artifact.call_args_list
    assert len(artifacts) == len(
        result.trials
    ), "Log every trial as an artifact"
    for step, (call, trial) in enumerate(
        zip(artifacts, result.trials), start=1
    ):
        assert (
            call.args[0]["scores"] == trial.scores
        ), "Preserve measured outputs"
        assert (
            call.args[0]["params"] == trial.params
        ), "Preserve parameter values"
        assert call.kwargs["step"] == step, "Preserve evaluation order"
        logger.dictionary.assert_any_call("scores", trial.scores, step=step)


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
    """Initial samples occupy one stratum per parameter, within grid tolerance.

    Rounding to the grid moves a point by at most half a grid step. The
    sorted values must therefore lie within half a step of their strata.
    """
    trials = BeaconSolver(_config(tmp_path, budget=8)).run(_square).trials

    modes = [t.extra["acquisition_mode"] for t in trials]
    assert modes == ["init"] * 8, f"Expected 8 initial evaluations, got {modes}"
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


def test_a_random_start_draws_the_end_values_as_often_as_the_others(
    tmp_path: Path,
) -> None:
    """``grid_uniform`` draws every grid value of every parameter alike.

    Seven parameters on an 11-value grid, as for the foil, and 500 points:
    each value should appear about 500 / 11 = 45 times per parameter. A
    Latin hypercube snapped to the grid gives the two end values half as
    many, since only half a grid step of the box rounds to each.
    """
    params = {f"x{i}": {"low": -1.0, "high": 1.0} for i in range(7)}
    cfg = _config(
        tmp_path,
        params=params,
        init_sampler="grid_uniform",
        budget=500,
        init_size=500,
        grid_step=0.2,
    )

    points = BeaconSolver(cfg)._start()

    assert points.shape == (500, 7), f"Expected 500 poses, got {points.shape}"
    keys = {tuple(np.round(p / 0.2).astype(int)) for p in points}
    assert len(keys) == 500, "No pose is drawn twice"
    ends = np.isclose(np.abs(points), 1.0).sum(axis=0) / 2
    interior = (~np.isclose(np.abs(points), 1.0)).sum(axis=0) / 9
    assert np.all(ends > 0.75 * interior), (
        "End values must be drawn about as often as interior ones, got "
        f"{ends.round(1).tolist()} against {interior.round(1).tolist()}"
    )


def test_a_random_search_measures_draws_and_never_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``init_size`` equal to ``budget``, no pose is chosen by the model.

    Every evaluation is a uniform grid draw, recorded as an initial point,
    on the grid, in the box and measured once.
    """

    def no_fit(*_: Any, **__: Any) -> None:
        raise AssertionError("A random search must not fit the model")

    monkeypatch.setattr(beacon, "_fit", no_fit)
    cfg = _config(tmp_path, init_sampler="grid_uniform", init_size=24)

    trials = BeaconSolver(cfg).run(_square).trials

    modes = [t.extra["acquisition_mode"] for t in trials]
    assert modes == ["init"] * 24, f"Expected 24 random draws, got {modes}"
    poses = np.array([[t.params["a"], t.params["b"]] for t in trials])
    on_grid = np.abs(poses / _STEP - np.round(poses / _STEP))
    assert np.all(on_grid < 1e-9), f"Every pose is on the grid, got {poses}"
    assert np.all(np.abs(poses) <= 1.0 + 1e-9), "Every pose is in the box"
    keys = {tuple(np.round(p / _STEP).astype(int)) for p in poses}
    assert len(keys) == 24, "No pose is measured twice"


def test_every_point_is_on_the_grid_in_the_box_and_measured_once(
    tmp_path: Path,
) -> None:
    """Points snap to the grid step, stay in bounds and never repeat."""
    trials = BeaconSolver(_config(tmp_path)).run(_square).trials

    assert (
        len(trials) == 24
    ), f"Expected the full evaluation budget, got {trials}"
    poses = np.array([[t.params["a"], t.params["b"]] for t in trials])
    assert np.all(
        np.abs(poses) <= 1.0 + 1e-9
    ), "All parameter values must stay within their bounds"
    on_grid = np.abs(poses / _STEP - np.round(poses / _STEP))
    assert np.all(on_grid < 1e-9), f"Every point is on the grid, got {poses}"
    keys = {tuple(np.round(p / _STEP).astype(int)) for p in poses}
    assert len(keys) == len(trials), "No point is measured twice"
    assert all(
        t.extra["acquisition_mode"] == "novelty" for t in trials[8:]
    ), "Evaluations after initialization must use novelty selection"


def test_beacon_fills_the_output_space_beyond_its_start_and_chance(
    tmp_path: Path,
) -> None:
    """BEACON improves coverage over initial and random samples."""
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
    assert (
        filled > start
    ), f"BEACON coverage must exceed the initial area of {start:.2f}"
    assert (
        filled > chance
    ), f"BEACON coverage must exceed random sampling area {chance:.2f}"


def test_a_seed_repeats_its_campaign_and_another_seed_does_not(
    tmp_path: Path,
) -> None:
    """The seed determines initialization and subsequent candidate selection."""

    def poses(seed: int) -> list[tuple[float, float]]:
        trials = BeaconSolver(_config(tmp_path, seed=seed)).run(_square).trials
        return [(t.params["a"], t.params["b"]) for t in trials]

    assert poses(3) == poses(
        3
    ), "The same seed must reproduce the evaluation sequence"
    assert poses(3) != poses(
        4
    ), "Different seeds must produce different evaluation sequences"


@pytest.mark.parametrize("sampler", ["lhs", "grid_uniform"])
def test_inadmissible_points_are_never_measured(
    tmp_path: Path, sampler: str
) -> None:
    """Initial and subsequent evaluations satisfy the admissibility filter."""

    def below_the_diagonal(poses: np.ndarray) -> np.ndarray:
        return poses[:, 0] + poses[:, 1] <= 0.5

    solver = BeaconSolver(
        _config(tmp_path, init_sampler=sampler), admissible=below_the_diagonal
    )
    trials = solver.run(_square).trials

    assert all(
        t.params["a"] + t.params["b"] <= 0.5 + 1e-9 for t in trials
    ), "No inadmissible point may be measured"


def test_a_failed_measurement_is_kept_out_of_the_model(tmp_path: Path) -> None:
    """Log incomplete evaluations without fitting or retrying them."""
    failed: list[tuple[float, float]] = []

    def flaky(params: dict[str, Any]) -> dict[str, float]:
        if len(failed) < 2 and params["a"] > 0:
            failed.append((params["a"], params["b"]))
            return {"lift_mn": math.nan}
        return _square(params)

    trials = BeaconSolver(_config(tmp_path)).run(flaky).trials

    assert len(failed) == 2, f"Two measurements fail, got {failed}"
    assert len(trials) == 24, "Failed evaluations must count toward the budget"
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


def test_every_trial_is_recorded_as_an_artifact(tmp_path: Path) -> None:
    """Preserve parameters, scores and diagnostics in evaluation order."""
    result = BeaconSolver(_config(tmp_path, budget=10)).run(_square)
    gg.finish()

    records = [asdict(trial) for trial in read_trials(tmp_path)]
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
    assert (
        result.objective_value is None
    ), "Novelty search must not return an objective optimum"


# --------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------- #
def _smooth(x: np.ndarray) -> np.ndarray:
    """Two smooth outputs over the unit square, in units like mN."""
    return np.column_stack(
        [
            10.0 * np.sin(3.0 * x[:, 0]) + 5.0 * x[:, 1],
            20.0 + 8.0 * np.cos(2.0 * x[:, 1]) - 4.0 * x[:, 0],
        ]
    )


def _fit_in_one_corner() -> tuple[_Fit, np.ndarray]:
    """The model fitted on 20 points in the square's lower-left quarter."""
    x = np.random.default_rng(1).uniform(high=0.5, size=(20, 2))
    return _fit(x, _smooth(x), n_iter=100, lr=0.1, seed=0), x


def test_the_models_mean_at_the_measured_points_smooths_their_noise() -> None:
    """Posterior means reduce error relative to noisy measurements."""
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(40, 2))
    truth = _smooth(x)
    measured = truth + rng.normal(scale=1.0, size=truth.shape)

    denoised = _denoised(_fit(x, measured, n_iter=100, lr=0.1, seed=0), x)

    noisy_error = float(np.sqrt(np.mean((measured - truth) ** 2)))
    denoised_error = float(np.sqrt(np.mean((denoised - truth) ** 2)))
    assert denoised_error < 0.6 * noisy_error, (
        f"The model's mean must remove most of the noise: error "
        f"{denoised_error:.3f}, against {noisy_error:.3f} measured"
    )


def test_a_thompson_draw_is_joint_so_nearby_points_agree() -> None:
    """Nearby candidates have similar sampled outcomes under joint sampling.

    Independent draws would lose this correlation in regions far from the
    training data.
    """
    fit, _ = _fit_in_one_corner()
    pair = np.array([[0.9, 0.9], [0.901, 0.9]])

    draws = np.array([_thompson_sample(fit, pair, seed=s) for s in range(40)])

    gap = np.abs(draws[:, 0] - draws[:, 1]).max(axis=0)
    spread = draws[:, 0].std(axis=0)
    assert np.all(
        gap < 0.05 * spread
    ), f"Nearby candidates must have correlated samples: {gap=}, {spread=}"


def test_draws_vary_little_where_measured_and_more_far_from_it() -> None:
    """Posterior samples vary more away from the training data."""
    fit, x = _fit_in_one_corner()
    points = np.vstack([x[:3], [[0.95, 0.95]]])

    draws = np.array([_thompson_sample(fit, points, seed=s) for s in range(40)])

    spread = draws.std(axis=0)
    assert np.all(spread[:3] < 0.2 * spread[3]), (
        f"Draws at measured points must vary less than far from them, "
        f"got spreads {spread.tolist()}"
    )


def test_the_model_is_fitted_and_drawn_in_double_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model factors and posterior samples use float64 before output scaling."""
    drawn: list[np.dtype[Any]] = []
    draw = beacon._draw

    def spy(*args: Any) -> Any:
        values, factored = draw(*args)
        drawn.append(values.dtype)
        return values, factored

    monkeypatch.setattr(beacon, "_draw", spy)
    fit, x = _fit_in_one_corner()

    _thompson_sample(fit, x, seed=0)

    assert fit.chol.dtype == np.float64, f"Got {fit.chol.dtype}"
    assert drawn == [np.float64], f"Every draw is float64, got {drawn}"


def test_beacon_leaves_the_process_jax_precision_as_it_was() -> None:
    """Fitting and sampling preserve the process-wide JAX precision setting."""
    probe = (
        "import jax\n"
        "import numpy as np\n"
        "from experiments.open_loop_optimization.shared.solvers import beacon\n"
        "x = np.random.default_rng(0).uniform(size=(6, 2))\n"
        "y = np.column_stack([x.sum(axis=1), x[:, 0] - x[:, 1]])\n"
        "fit = beacon._fit(x, y, n_iter=5, lr=0.1, seed=0)\n"
        "beacon._thompson_sample(fit, x, seed=0)\n"
        "print(jax.config.read('jax_enable_x64'))\n"
    )

    enabled = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert (
        enabled == "False"
    ), "BEACON must not switch the whole process's JAX to float64"


def test_beacon_loads_neither_torch_nor_gpytorch() -> None:
    """Importing the JAX solver does not load torch or gpytorch."""
    probe = (
        "import sys\n"
        "import experiments.open_loop_optimization.shared.solvers.beacon\n"
        "print(sorted({'torch', 'gpytorch'} & set(sys.modules)))\n"
    )

    loaded = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert loaded == "[]", f"BEACON must load neither, got {loaded}"


# --------------------------------------------------------------------- #
# The novelty score
# --------------------------------------------------------------------- #
def test_novelty_is_the_mean_distance_to_the_k_nearest_outcomes() -> None:
    """Novelty uses distances scaled by each output standard deviation."""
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
        ({"outputs": []}, "at least one"),
        ({"outputs": ["drag", "drag"]}, "unique"),
        ({"outputs": ["drag", " "]}, "nonempty"),
        ({"outputs": ["drag", 3]}, "score name"),
        ({"outputs": "drag"}, "score name"),
        ({"novelty_k": 0}, "novelty_k"),
        ({"params": {"a": {"low": -1.0, "high": 1.05}}}, "grid step"),
        ({"params": {"a": {"low": 1.0, "high": -1.0}}}, "low"),
        ({"grid_step": math.inf}, "grid_step"),
        ({"gp_lr": math.inf}, "gp_lr"),
        ({"params": {"a": {"low": 0.0, "high": math.inf}}}, "finite"),
        ({"budget": 5.5}, "budget"),
        ({"init_size": 2.5}, "init_size"),
        ({"candidate_pool_size": 2.5}, "candidate_pool_size"),
        ({"novelty_k": 1.5}, "novelty_k"),
        ({"gp_n_iter": 1.5}, "gp_n_iter"),
        ({"seed": -1}, "seed"),
        ({"init_sampler": "sobol"}, "init_sampler"),
    ],
    ids=[
        "init-small",
        "init-past-budget",
        "no-outputs",
        "duplicate-outputs",
        "blank-output",
        "nonstring-output",
        "string-not-list",
        "k",
        "off-grid",
        "box",
        "infinite-grid",
        "infinite-learning-rate",
        "infinite-bound",
        "fractional-budget",
        "fractional-init",
        "fractional-pool",
        "fractional-neighbors",
        "fractional-iterations",
        "negative-seed",
        "unknown-sampler",
    ],
)
def test_a_config_beacon_cannot_run_is_refused(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    """Invalid settings raise before any evaluation."""
    with pytest.raises(ValueError, match=match):
        _config(tmp_path, **overrides)


def test_every_value_is_the_grids_own_number(tmp_path: Path) -> None:
    """Evaluator inputs use grid values rounded to ten decimal places.

    This removes arithmetic artifacts such as 0.20000000000000018 from
    commanded and logged parameter values.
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
    ), f"Parameter values must match the rounded grid, got {values}"


def test_suggestions_allow_pending_work_and_out_of_order_observations(
    tmp_path: Path,
) -> None:
    """Selection is repeatable, excludes pending points, and does no I/O."""
    solver = BeaconSolver(_config(tmp_path, init_size=3, budget=5, gp_n_iter=3))
    pending = []
    for _ in range(3):
        proposal = solver.suggest([], pending)
        assert proposal is not None, "Allocate each initial candidate"
        pending.append(proposal)
    assert (
        len({tuple(p.params.values()) for p in pending}) == 3
    ), "No duplicate reservations"
    assert solver.suggest([], pending) is None, "Wait for initial measurements"
    history = [beacon.observe(p, _square(p.params)) for p in pending]
    proposal = solver.suggest(history)
    assert proposal == solver.suggest(
        list(reversed(history))
    ), "Completion order does not affect selection"
    assert proposal is not None, "A model-based candidate is available"
    next_proposal = solver.suggest(history, [proposal])
    assert next_proposal is not None, "Another candidate is available"
    assert next_proposal.params != proposal.params, "Exclude pending candidates"
    assert (
        solver.suggest(history, [proposal, next_proposal]) is None
    ), "Pending work counts toward budget"
    assert not read_trials(
        tmp_path
    ), "Suggestion and observation do not record trials"


def test_numerical_settings_can_be_overridden(tmp_path: Path) -> None:
    """YAML-style overrides reach model fitting and posterior sampling."""
    cfg = _config(
        tmp_path,
        budget=4,
        init_size=3,
        gp_n_iter=2,
        numerics={
            "fit_bucket": 4,
            "pool_bucket": 8,
            "noise_floor": 0.002,
            "min_spread": 1e-6,
            "draw_jitter": [1e-6, 1e-3],
        },
    )
    result = BeaconSolver(cfg).run(_square)
    assert (
        len(result.trials) == cfg.budget
    ), "Search uses custom numerical settings"
    assert cfg.numerics.fit_bucket == 4, "Numerical overrides are retained"


@pytest.mark.parametrize(
    "numerics",
    [
        {"fit_bucket": 0},
        {"min_spread": -1},
        {"noise_floor": float("nan")},
        {"draw_jitter": []},
    ],
)
def test_invalid_numerical_settings_are_rejected(
    tmp_path: Path, numerics: dict[str, Any]
) -> None:
    """Invalid numerical settings fail before fitting starts."""
    with pytest.raises(ValueError, match="must"):
        _config(tmp_path, numerics=numerics)


@pytest.mark.parametrize(
    ("n_params", "n_outputs"), [(1, 1), (3, 1), (1, 3), (4, 5)]
)
def test_search_supports_independent_parameter_and_output_dimensions(
    tmp_path: Path, n_params: int, n_outputs: int
) -> None:
    """Run model-based selection for scalar and vector measurements."""
    outputs = (
        ["drag"]
        if n_outputs == 1
        else [f"output_{i}" for i in reversed(range(n_outputs))]
    )
    cfg = _config(
        tmp_path,
        params={
            f"control_{i}": {"low": 0.0, "high": 1.0} for i in range(n_params)
        },
        outputs=outputs,
        budget=6,
        init_size=4,
        candidate_pool_size=40,
        gp_n_iter=5,
        numerics={"fit_bucket": 8, "pool_bucket": 8},
    )

    def evaluate(params: dict[str, Any]) -> dict[str, float]:
        position = sum(params.values()) / n_params
        scores = {
            name: float((i + 1) * np.sin(position + i))
            for i, name in enumerate(outputs)
        }
        if n_outputs > 1:
            scores[outputs[-1]] = 7.0
        # Extra diagnostics are logged, but do not add a model dimension.
        return {"confidence": 0.9, **dict(reversed(list(scores.items())))}

    solver = BeaconSolver(cfg)
    trials = solver.run(evaluate).trials
    assert (
        trials == solver.run(evaluate).trials
    ), "Repeatable for each dimension"
    assert len(trials) == cfg.budget, "Complete the evaluation budget"
    assert (
        len({tuple(t.params.values()) for t in trials}) == cfg.budget
    ), "No repeated inputs"
    for trial in trials[cfg.init_size :]:
        assert (
            trial.extra["acquisition_mode"] == "novelty"
        ), "Fit the model after initialization"
        assert (
            list(trial.extra["predicted"]) == outputs
        ), "Preserve configured output order"
        assert np.isfinite(
            list(trial.extra["predicted"].values())
        ).all(), "Finite predictions, including constant outputs"
        assert math.isfinite(trial.extra["acquisition"]), "Finite novelty score"
        assert trial.scores == evaluate(
            trial.params
        ), "Preserve measurements and diagnostics"
    records = [asdict(trial) for trial in read_trials(tmp_path)]
    assert [r["scores"] for r in records] == [
        t.scores for t in trials
    ], "Persist all measured outputs"


@pytest.mark.parametrize("n_outputs", [1, 3, 5])
def test_posterior_matches_dense_conditioning_in_each_dimension(
    n_outputs: int,
) -> None:
    """Padding and output flattening preserve Gaussian conditioning."""
    rng = np.random.default_rng(31)
    x = rng.uniform(size=(11, 2))
    y = np.column_stack(
        [
            (i + 1) * np.sin((i + 1) * x[:, 0]) + x[:, 1] + 10 * i
            for i in range(n_outputs)
        ]
    )
    numerics = BeaconNumerics(fit_bucket=8, pool_bucket=8)
    fit = _fit(x, y, n_iter=10, lr=0.1, seed=4, numerics=numerics)
    params = {name: np.asarray(value) for name, value in fit.params.items()}
    lengthscale = np.logaddexp(0, params["raw_lengthscale"])
    output_covariance = params["output_factor"] @ params[
        "output_factor"
    ].T + np.diag(np.logaddexp(0, params["raw_output_var"]))

    def covariance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        distance = np.sqrt(5) * np.linalg.norm(
            (a[:, None, :] - b[None, :, :]) / lengthscale, axis=-1
        )
        kernel = (1 + distance + distance**2 / 3) * np.exp(-distance)
        return np.kron(kernel, output_covariance)

    noise = (
        np.logaddexp(0, params["raw_output_noise"])
        + np.logaddexp(0, params["raw_noise"])
        + 2 * numerics.noise_floor
    )
    training_covariance = covariance(x, x) + np.diag(np.tile(noise, len(x)))
    residual = ((y - fit.mean) / fit.spread - params["mean"]).reshape(-1)
    solved = np.linalg.solve(training_covariance, residual)
    expected_mean = (
        np.tile(params["mean"], len(x)) + covariance(x, x) @ solved
    ).reshape(len(x), n_outputs) * fit.spread + fit.mean
    np.testing.assert_allclose(
        _denoised(fit, x, numerics), expected_mean, atol=1e-7, rtol=1e-7
    )

    candidates = np.array([[0.1, 0.9], [0.2, 0.3], [0.8, 0.7]])
    cross = covariance(candidates, x)
    mean = np.tile(params["mean"], len(candidates)) + cross @ solved
    posterior = covariance(candidates, candidates) - cross @ np.linalg.solve(
        training_covariance, cross.T
    )
    factor = np.linalg.cholesky(
        posterior + numerics.draw_jitter[0] * np.eye(len(mean))
    )
    expected_draw = (
        mean + factor @ np.random.default_rng(13).standard_normal(len(mean))
    ).reshape(len(candidates), n_outputs) * fit.spread + fit.mean
    np.testing.assert_allclose(
        _thompson_sample(fit, candidates, seed=13, numerics=numerics),
        expected_draw,
        atol=1e-7,
        rtol=1e-7,
    )


@pytest.mark.parametrize("n_outputs", [1, 3, 5])
def test_novelty_uses_every_configured_coordinate(n_outputs: int) -> None:
    """Standardized distances include every output coordinate."""
    spread = np.arange(1, n_outputs + 1, dtype=float)
    archive = np.array([np.zeros(n_outputs), spread])
    sampled = np.array([2.5 * spread, np.zeros(n_outputs)])
    assert novelty_score(sampled, archive, spread, k=2) == pytest.approx(
        [2 * math.sqrt(n_outputs), 0.5 * math.sqrt(n_outputs)]
    ), "Mean distances in the full output space"


def test_an_invalid_later_output_excludes_the_measurement(
    tmp_path: Path,
) -> None:
    """Filtering validates all outputs, including those after the first pair."""
    cfg = _config(
        tmp_path,
        outputs=["lift", "drag", "torque"],
        budget=5,
        init_size=3,
        candidate_pool_size=30,
        gp_n_iter=5,
        numerics={"fit_bucket": 4, "pool_bucket": 4},
    )
    calls = 0

    def evaluate(params: dict[str, Any]) -> dict[str, float]:
        nonlocal calls
        calls += 1
        return {
            "lift": params["a"],
            "drag": params["b"],
            "torque": math.nan if calls == 1 else params["a"] + params["b"],
        }

    trials = BeaconSolver(cfg).run(evaluate).trials
    assert math.isnan(
        trials[0].scores["torque"]
    ), "Preserve invalid measurements in the log"
    assert len(trials) == cfg.budget, "Failed measurements count toward budget"
    assert np.isfinite(
        list(trials[-1].extra["predicted"].values())
    ).all(), "Exclude incomplete vectors from fitting"


# --------------------------------------------------------------------- #
# An objective instead of novelty
# --------------------------------------------------------------------- #
def _lift(outcomes: np.ndarray) -> np.ndarray:
    """The toy objective: the first output, a + b, at most 2 at (1, 1)."""
    return outcomes[:, 0]


def _true_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> list[np.ndarray]:
    """Replace each Thompson draw by the candidates' true outcomes.

    Returns the list each pick's candidates, in the box, are appended to.
    """
    pools: list[np.ndarray] = []

    def truth(fit: Any, x: np.ndarray, seed: int, **kwargs: Any) -> np.ndarray:
        points = -1.0 + 2.0 * np.asarray(x)
        pools.append(points)
        return np.column_stack(
            [points[:, 0] + points[:, 1], points[:, 0] - points[:, 1]]
        )

    monkeypatch.setattr(beacon, "_thompson_sample", truth)
    return pools


def _keys(points: np.ndarray) -> set[tuple[int, int]]:
    """Points by their grid indices."""
    return {
        (round(float(a) / _STEP), round(float(b) / _STEP)) for a, b in points
    }


def test_with_an_objective_each_pick_is_the_sampled_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The candidate whose sampled outcome scores highest is measured.

    With the draw replaced by the true outcomes, each pick must be its
    pool's best point by the objective, recorded under the objective's
    name with the score and the outcome it was picked for.
    """
    pools = _true_draws(monkeypatch)

    trials = (
        BeaconSolver(
            _config(tmp_path, budget=12), objective=_lift, objective_name="lift"
        )
        .run(_square)
        .trials
    )

    assert len(pools) == 4, f"One pool per pick after the start, got {pools}"
    for trial, pool in zip(trials[8:], pools, strict=True):
        picked = trial.params["a"] + trial.params["b"]
        assert picked == pytest.approx(
            pool.sum(axis=1).max()
        ), f"The pool's best by the objective, got {trial.params}"
        assert (
            trial.extra["acquisition_mode"] == "lift"
        ), f"Recorded under the objective's name, got {trial.extra}"
        assert trial.extra["acquisition"] == pytest.approx(
            picked
        ), f"With the score it was picked for, got {trial.extra}"
        assert trial.extra["predicted"]["lift_mn"] == pytest.approx(
            picked
        ), f"And the outcome it was picked for, got {trial.extra}"


def test_an_objective_adds_the_best_points_neighbours_to_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One grid step either way, and either end of its box, joint by joint.

    Around the best points measured so far, so a search can walk to an
    optimum on the box's edge, which random grid points seldom reach.
    """
    pools = _true_draws(monkeypatch)

    trials = (
        BeaconSolver(
            _config(tmp_path, budget=9, candidate_pool_size=1),
            objective=_lift,
            objective_name="lift",
        )
        .run(_square)
        .trials
    )

    best = max(trials[:8], key=lambda t: t.params["a"] + t.params["b"])
    a, b = best.params["a"], best.params["b"]
    around = [
        (a - _STEP, b),
        (a + _STEP, b),
        (a, b - _STEP),
        (a, b + _STEP),
        (-1.0, b),
        (1.0, b),
        (a, -1.0),
        (a, 1.0),
    ]
    measured = _keys(
        np.array([[t.params["a"], t.params["b"]] for t in trials[:8]])
    )
    expected = {
        key
        for key in _keys(np.array(around))
        if all(abs(i) <= round(1.0 / _STEP) for i in key)
        and key not in measured
    }
    assert expected <= _keys(
        pools[0]
    ), f"The best point {(a, b)}'s neighbours must be candidates: {pools[0]}"


def test_novelty_keeps_its_pool_of_random_points_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an objective, BEACON's candidates are as they were."""
    pools = _true_draws(monkeypatch)

    BeaconSolver(_config(tmp_path, budget=9, candidate_pool_size=1)).run(
        _square
    )

    assert len(pools[0]) <= 1, f"One random point, no neighbours: {pools[0]}"


def test_an_objective_search_measures_its_own_latin_hypercube_first(
    tmp_path: Path,
) -> None:
    """Without a start: init_size points, then picks."""
    trials = (
        BeaconSolver(
            _config(tmp_path / "search", budget=10),
            objective=_lift,
            objective_name="lift",
        )
        .run(_square)
        .trials
    )

    modes = [t.extra["acquisition_mode"] for t in trials]
    assert modes == ["init"] * 8 + ["lift"] * 2, f"Got {modes}"


def test_a_start_seeds_the_model_and_is_not_measured_again(
    tmp_path: Path,
) -> None:
    """A previous campaign's trials replace the Latin hypercube.

    The budget counts the new points only, none of them a point the start
    measured, and only the new points are recorded.
    """
    first = BeaconSolver(_config(tmp_path / "first", budget=10)).run(_square)
    asked: list[dict[str, Any]] = []

    def counting(params: dict[str, Any]) -> dict[str, float]:
        asked.append(params)
        return _square(params)

    logger = MagicMock(spec=gg.GogglesLogger)
    second = (
        BeaconSolver(
            # init_size is unused with a start; 2 keeps the config valid.
            _config(tmp_path / "second", budget=5, init_size=2),
            objective=_lift,
            objective_name="lift",
            start=first.trials,
            logger=logger,
        )
        .run(counting)
        .trials
    )

    assert len(second) == len(asked) == 5, f"5 new points, got {asked}"
    assert all(
        t.extra["acquisition_mode"] == "lift" for t in second
    ), "No start of its own: every point is a pick"
    old = _keys(
        np.array([[t.params["a"], t.params["b"]] for t in first.trials])
    )
    new = _keys(np.array([[t.params["a"], t.params["b"]] for t in second]))
    assert not old & new, f"No point is measured again: {old & new}"
    recorded = [call.args[0] for call in logger.artifact.call_args_list]
    assert recorded == [
        asdict(trial) for trial in second
    ], "Record only newly measured points"


def test_an_objective_pick_records_the_best_point_by_the_models_mean(
    tmp_path: Path,
) -> None:
    """The model's mean, not one reading, says which measured point leads.

    On the noise-free toy, that is the measured point with the highest
    a + b, its mean near its value: 8 points fitted in a few steps smooth
    it a little.
    """
    trials = (
        BeaconSolver(
            _config(tmp_path, budget=9), objective=_lift, objective_name="lift"
        )
        .run(_square)
        .trials
    )

    leader = trials[8].extra["best_by_mean"]
    best = max(trials[:8], key=lambda t: t.params["a"] + t.params["b"])
    assert leader["params"] == pytest.approx(
        best.params
    ), f"The best measured point, got {leader}"
    assert leader["objective"] == pytest.approx(
        best.params["a"] + best.params["b"], abs=0.25
    ), f"Its mean near its value, got {leader}"


@pytest.mark.parametrize("n_outputs", [1, 3])
def test_objective_suggestions_support_dimensions_and_pending_work(
    tmp_path: Path, n_outputs: int
) -> None:
    """Objective selection keeps the generic output and scheduling contract."""
    outputs = [f"y{i}" for i in range(n_outputs)]
    cfg = _config(
        tmp_path,
        outputs=outputs,
        budget=6,
        init_size=3,
        candidate_pool_size=20,
        gp_n_iter=2,
    )
    solver = BeaconSolver(cfg, objective=lambda y: -np.sum(y**2, axis=1))
    history = []
    for _ in range(cfg.init_size):
        proposal = solver.suggest(history)
        assert proposal is not None, "Initial proposal"
        scores = {
            name: proposal.params["a"] + i for i, name in enumerate(outputs)
        }
        history.append(beacon.observe(proposal, scores))
    proposal = solver.suggest(history)
    assert proposal is not None, "Objective proposal"
    assert list(proposal.extra["predicted"]) == outputs, "All output dimensions"
    assert proposal.extra["acquisition_mode"] == "objective", "Objective mode"
    assert proposal == solver.suggest(
        list(reversed(history))
    ), "Order independent"
    next_proposal = solver.suggest(history, [proposal])
    assert next_proposal is not None, "Another candidate is available"
    assert (
        next_proposal.params != proposal.params
    ), "Pending points are excluded"


@pytest.mark.parametrize("n_outputs", [1, 3])
def test_warm_start_supports_output_dimensions_and_pending_work(
    tmp_path: Path, n_outputs: int
) -> None:
    """Source trials fit the model without spending the new proposal budget."""
    outputs = [f"y{i}" for i in range(n_outputs)]
    cfg = _config(
        tmp_path,
        outputs=outputs,
        budget=3,
        init_size=2,
        candidate_pool_size=20,
        gp_n_iter=2,
    )
    start = [
        Trial(
            str(i),
            {"a": value, "b": 0.0},
            {name: value + j for j, name in enumerate(outputs)},
            {},
        )
        for i, value in enumerate([-1.0, 1.0])
    ]
    solver = BeaconSolver(cfg, start=start)
    proposal = solver.suggest([])
    assert proposal is not None, "A model-based proposal is available"
    assert (
        proposal.extra["acquisition_mode"] == "novelty"
    ), "Warm start skips initialization"
    assert (
        list(proposal.extra["predicted"]) == outputs
    ), "Every output is fitted"
    second = solver.suggest([], [proposal])
    assert second is not None, "Another proposal is available"
    assert second.params != proposal.params, "Pending points are excluded"
    assert (
        solver.suggest([], [proposal, second, second]) is None
    ), "Budget counts only new proposals"


@pytest.mark.parametrize(
    "params", [{"a": math.nan, "b": 0.0}, {"a": 2.0, "b": 0.0}, {"other": 0.0}]
)
def test_warm_start_rejects_incompatible_parameters(
    tmp_path: Path, params: dict[str, float]
) -> None:
    """Invalid source controls fail before model fitting or evaluation."""
    with pytest.raises(ValueError, match="Warm-start"):
        BeaconSolver(
            _config(tmp_path),
            start=[Trial("source", params, {"u": 0.0, "v": 0.0}, {})],
        )


def test_warm_start_rejects_inadmissible_trials(tmp_path: Path) -> None:
    """A source point the filter refuses cannot enter the model."""

    def below_the_diagonal(poses: np.ndarray) -> np.ndarray:
        return poses[:, 0] + poses[:, 1] <= 0.5

    source = Trial(
        "source", {"a": 0.5, "b": 0.5}, {"lift_mn": 1.0, "drag_mn": 0.0}, {}
    )
    with pytest.raises(ValueError, match="outside the search constraints"):
        BeaconSolver(
            _config(tmp_path), admissible=below_the_diagonal, start=[source]
        )

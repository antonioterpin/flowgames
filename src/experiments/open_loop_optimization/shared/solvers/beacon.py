"""BEACON solver: fill a two-output space in as few measurements as possible.

BEACON (Tang, Chakrabarty & Paulson, "BEACON: a Bayesian optimization
inspired strategy for efficient novelty search", Digital Discovery, 2026)
searches for novelty rather than an optimum: it spreads its measurements
over the space of outcomes, so the region a system can reach fills
quickly and its boundary can be drawn around them.

A campaign measures a Latin-hypercube start, then one point at a time:

1. fit a Gaussian process to both outputs of every measurement so far: a
   Matern-5/2 kernel with one lengthscale per parameter, times a learned
   rank-1 covariance between the two outputs;
2. replace each measured outcome by the process's mean there, so that
   measurement noise never passes for a distinct outcome;
3. draw ``candidate_pool_size`` random points on the grid, keep the
   admissible ones not yet measured, and draw one joint sample of both
   outputs over them from the process;
4. measure the candidate whose sampled outcome lies farthest, on average,
   from its ``novelty_k`` nearest measured outcomes, each output divided
   by its spread.

The model is fitted and sampled with JAX, in float64 inside BEACON's own
calls only, so the process's JAX precision is left as it was. Every point
lies on a grid over the named parameters' box, and none is measured
twice. The evaluator returns the two outputs under the names
``outputs`` gives; a measurement without both, finite, is recorded but
kept out of the model. The solver is built in code with its evaluator,
which measures one point at a time in a running session, so it is not in
the subprocess-per-trial registry.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.linalg import cho_solve, solve_triangular
from scipy.stats.qmc import LatinHypercube, scale

from experiments.open_loop_optimization.shared.solvers._io import (
    write_trials_jsonl,
)
from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    SolverResult,
    Trial,
)

Admissible = Callable[[np.ndarray], np.ndarray]
"""Maps points, shape ``(n, n_params)``, to whether each may be measured."""

_N_OUTPUTS = 2
# Redraw rounds for a start whose points are inadmissible or repeat.
_LHS_MAX_ATTEMPTS = 20
# Separates the fit's, the pool's and the sample's random streams per
# point, so changing one setting does not reshuffle the others.
_SEED_STRIDE = 1_000_003
# An output that did not vary is not standardized by a zero spread.
_MIN_SPREAD = 1e-8
# Grid values are rounded to this many decimals, so low + k * step is the
# grid's own number rather than one with float error.
_GRID_DECIMALS = 10
# Each noise term's floor, in standardized units: it keeps the fit's
# covariance positive definite.
_NOISE_FLOOR = 1e-4
# Jitter tried in turn on the diagonal of the draw's covariance, in
# standardized units, until the covariance factors.
_DRAW_JITTER = (1e-8, 1e-6, 1e-4)
# Measured and candidate points are padded to a multiple of these, so the
# compiled model is reused from one pick to the next rather than compiled
# again for every new count.
_FIT_BUCKET = 32
_POOL_BUCKET = 512


@dataclass
class BeaconSolverConfig:
    """Settings for :class:`BeaconSolver`.

    Attributes:
        params: Each parameter's box, ``{name: {"low": ..., "high": ...}}``,
            in the order points are given to the evaluator.
        outputs: The two score names the evaluator returns and BEACON
            models, such as ``["lift_mn", "drag_mn"]``.
        artifacts_dir: Where ``trials.jsonl`` is written.
        budget: Points to measure, the start included.
        init_size: Latin-hypercube points measured first.
        candidate_pool_size: Random grid points drawn for each pick.
        novelty_k: Measured outcomes the novelty score averages over.
        gp_n_iter: Adam steps per fit of the process.
        gp_lr: Adam's learning rate.
        grid_step: Grid spacing, the same for every parameter.
        seed: Seeds the start, the fits, the pools and the samples.
    """

    params: dict[str, dict[str, float]]
    outputs: list[str]
    artifacts_dir: Path
    budget: int = 500
    init_size: int = 40
    candidate_pool_size: int = 5000
    novelty_k: int = 5
    gp_n_iter: int = 100
    gp_lr: float = 0.1
    grid_step: float = 0.2
    seed: int = 0

    def __post_init__(self) -> None:
        """Validates the settings.

        Raises:
            ValueError: If there are not two outputs, a box is empty or
                not a whole number of grid steps, ``init_size`` is not
                between 2 and ``budget``, or a count or rate is not
                positive.
        """
        if len(self.outputs) != _N_OUTPUTS:
            raise ValueError(
                f"BEACON models two outputs, got {list(self.outputs)}."
            )
        if not self.params:
            raise ValueError("BEACON needs at least one parameter.")
        if not self.grid_step > 0:
            raise ValueError(
                f"grid_step must be positive, got {self.grid_step}."
            )
        for name, box in self.params.items():
            low, high = float(box["low"]), float(box["high"])
            if not low < high:
                raise ValueError(
                    f"{name}: low must be below high, got {low} and {high}."
                )
            steps = (high - low) / self.grid_step
            if not math.isclose(steps, round(steps), abs_tol=1e-9):
                raise ValueError(
                    f"{name}: [{low}, {high}] is not a whole number of grid "
                    f"steps of {self.grid_step}."
                )
        if not 2 <= self.init_size <= self.budget:
            raise ValueError(
                f"init_size must be between 2 and budget ({self.budget}), "
                f"got {self.init_size}."
            )
        for name in ("novelty_k", "candidate_pool_size", "gp_n_iter"):
            if getattr(self, name) < 1:
                raise ValueError(
                    f"{name} must be at least 1, got {getattr(self, name)}."
                )
        if not self.gp_lr > 0:
            raise ValueError(f"gp_lr must be positive, got {self.gp_lr}.")


def novelty_score(
    sampled: np.ndarray, archive: np.ndarray, spread: np.ndarray, k: int
) -> np.ndarray:
    """Each sampled outcome's mean distance to its ``k`` nearest archived.

    Args:
        sampled: Sampled outcomes, shape ``(n, 2)``.
        archive: Measured outcomes, shape ``(m, 2)``.
        spread: Each output's spread; distances are taken after dividing
            by it, so neither output dominates by its units.
        k: Neighbours to average over, at most ``m``.

    Returns:
        Shape ``(n,)``: higher is more novel.

    Raises:
        ValueError: If ``k`` is not positive or the archive is empty.
    """
    if k < 1:
        raise ValueError(f"k must be positive, got {k}.")
    if len(archive) == 0:
        raise ValueError("The novelty score needs a non-empty archive.")
    diff = (sampled[:, None, :] - archive[None, :, :]) / spread
    dist = np.sqrt((diff**2).sum(axis=-1))
    k_eff = min(k, dist.shape[1])
    nearest = np.partition(dist, k_eff - 1, axis=1)[:, :k_eff]
    return nearest.mean(axis=1)


_Params = dict[str, jax.Array]


def _matern52(
    x1: jax.Array, x2: jax.Array, lengthscale: jax.Array
) -> jax.Array:
    """Matern-5/2 correlation between two sets of points.

    Args:
        x1: Points, ``(n1, n_params)``.
        x2: Points, ``(n2, n_params)``.
        lengthscale: One lengthscale per parameter.

    Returns:
        The correlations, ``(n1, n2)``.
    """
    centre = x1.mean(axis=0)
    a = (x1 - centre) / lengthscale
    b = (x2 - centre) / lengthscale
    squared = (
        (a**2).sum(axis=1)[:, None]
        + (b**2).sum(axis=1)[None, :]
        - 2.0 * a @ b.T
    )
    # Floored before the root, whose gradient at 0 is infinite.
    scaled = math.sqrt(5.0) * jnp.sqrt(jnp.maximum(squared, 1e-30))
    return (1.0 + scaled + scaled**2 / 3.0) * jnp.exp(-scaled)


def _prior(params: _Params, x1: jax.Array, x2: jax.Array) -> jax.Array:
    """Both outputs' prior covariance between two sets of points.

    Args:
        params: The model's parameters.
        x1: Points, ``(n1, n_params)``.
        x2: Points, ``(n2, n_params)``.

    Returns:
        The covariance, ``(n1 * 2, n2 * 2)``: each point's two outputs
        side by side.
    """
    factor = params["output_factor"]
    outputs = factor @ factor.T + jnp.diag(
        jax.nn.softplus(params["raw_output_var"])
    )
    lengthscale = jax.nn.softplus(params["raw_lengthscale"])
    return jnp.kron(_matern52(x1, x2, lengthscale), outputs)


def _noise(params: _Params, n: int) -> jax.Array:
    """Each measured value's noise variance, an output's plus a shared one.

    Args:
        params: The model's parameters.
        n: Measured points.

    Returns:
        The variances, ``(n * 2,)``, in the order of :func:`_prior`.
    """
    per_output = jax.nn.softplus(params["raw_output_noise"]) + _NOISE_FLOOR
    shared = jax.nn.softplus(params["raw_noise"]) + _NOISE_FLOOR
    return jnp.tile(per_output, n) + shared


def _padded(values: np.ndarray, bucket: int) -> tuple[np.ndarray, np.ndarray]:
    """``values`` with zero rows after them, up to a multiple of ``bucket``.

    Args:
        values: One row per point.
        bucket: The padded length is a multiple of it.

    Returns:
        The padded rows, and which of their outputs' values are real,
        ``(n_padded * 2,)`` in the order of :func:`_prior`.
    """
    size = bucket * math.ceil(len(values) / bucket)
    padding = np.zeros((size - len(values), *values.shape[1:]))
    real = np.repeat(np.arange(size) < len(values), _N_OUTPUTS)
    return np.concatenate([values, padding]), real


def _masked(covariance: jax.Array, real: jax.Array) -> jax.Array:
    """``covariance`` with every padded value's row and column the identity's.

    The padding comes after the real values, so the Cholesky factor of the
    result is the real values' own factor, then the identity.

    Args:
        covariance: Over real and padded values.
        real: Which values are real.

    Returns:
        The masked covariance.
    """
    both = real[:, None] & real[None, :]
    return jnp.where(both, covariance, jnp.eye(len(real)))


def _factorised(
    params: _Params, x: jax.Array, y: jax.Array, real: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The measurements' covariance, factored, and their residuals.

    Args:
        params: The model's parameters.
        x: Measured points, padded, ``(n, n_params)``.
        y: Their standardized outcomes, padded, ``(n, 2)``.
        real: Which values are real.

    Returns:
        The covariance's Cholesky factor, the residuals from the mean (0
        where padded), and the covariance's solve against them.
    """
    covariance = _prior(params, x, x) + jnp.diag(_noise(params, len(x)))
    chol = jnp.linalg.cholesky(_masked(covariance, real))
    residual = jnp.where(real, (y - params["mean"]).reshape(-1), 0.0)
    return chol, residual, cho_solve((chol, True), residual)


def _loss(
    params: _Params, x: jax.Array, y: jax.Array, real: jax.Array
) -> jax.Array:
    """The negative log marginal likelihood, per measured value.

    Args:
        params: The model's parameters.
        x: Measured points, padded, ``(n, n_params)``.
        y: Their standardized outcomes, padded, ``(n, 2)``.
        real: Which values are real.

    Returns:
        The loss, a scalar.
    """
    chol, residual, solved = _factorised(params, x, y, real)
    count = real.sum()
    log_likelihood = (
        -0.5 * residual @ solved
        - jnp.log(jnp.diag(chol)).sum()
        - 0.5 * count * math.log(2.0 * math.pi)
    )
    return -log_likelihood / count


@partial(jax.jit, static_argnames="n_iter")
def _optimise(
    params: _Params,
    x: jax.Array,
    y: jax.Array,
    real: jax.Array,
    n_iter: int,
    lr: float,
) -> _Params:
    """``n_iter`` Adam steps down the loss.

    Args:
        params: The starting parameters.
        x: Measured points, padded, ``(n, n_params)``.
        y: Their standardized outcomes, padded, ``(n, 2)``.
        real: Which values are real.
        n_iter: Adam steps.
        lr: Adam's learning rate.

    Returns:
        The fitted parameters.
    """
    optimiser = optax.adam(lr)

    def step(
        _: int, carry: tuple[_Params, optax.OptState]
    ) -> tuple[_Params, optax.OptState]:
        current, state = carry
        gradient = jax.grad(_loss)(current, x, y, real)
        updates, state = optimiser.update(gradient, state)
        return cast(_Params, optax.apply_updates(current, updates)), state

    fitted, _ = jax.lax.fori_loop(
        0, n_iter, step, (params, optimiser.init(params))
    )
    return fitted


class _Fit(NamedTuple):
    """A fitted model and its standardization.

    Attributes:
        params: The fitted parameters.
        x: The measured points, padded.
        real: Which of their values are real.
        chol: The Cholesky factor of their covariance.
        solved: The covariance's solve against their residuals.
        mean: Each output's mean, in its units.
        spread: Each output's spread, in its units.
    """

    params: _Params
    x: jax.Array
    real: jax.Array
    chol: jax.Array
    solved: jax.Array
    mean: np.ndarray
    spread: np.ndarray


def _fit(
    x: np.ndarray, y: np.ndarray, *, n_iter: int, lr: float, seed: int
) -> _Fit:
    """Fits the model by maximizing its marginal likelihood.

    Each lengthscale, output variance and noise starts at ``softplus(0)``,
    each output's mean at 0, and the outputs' covariance factor at random.

    Args:
        x: Measured points in the unit cube, ``(n, n_params)``.
        y: Their outcomes, ``(n, 2)``.
        n_iter: Adam steps.
        lr: Adam's learning rate.
        seed: Seeds the outputs' covariance factor.

    Returns:
        The fitted model, with what every prediction reuses, and the
        outcomes' mean and spread, recomputed from ``y``.
    """
    mean = y.mean(axis=0)
    spread = np.where(y.std(axis=0) < _MIN_SPREAD, 1.0, y.std(axis=0))
    factor = np.random.default_rng(seed).standard_normal((_N_OUTPUTS, 1))
    padded_x, real = _padded(x, _FIT_BUCKET)
    padded_y, _ = _padded((y - mean) / spread, _FIT_BUCKET)
    with jax.enable_x64(True):
        train = (
            jnp.asarray(padded_x),
            jnp.asarray(padded_y),
            jnp.asarray(real),
        )
        start: _Params = {
            "mean": jnp.zeros(_N_OUTPUTS),
            "raw_lengthscale": jnp.zeros(x.shape[1]),
            "output_factor": jnp.asarray(factor),
            "raw_output_var": jnp.zeros(_N_OUTPUTS),
            "raw_output_noise": jnp.zeros(_N_OUTPUTS),
            "raw_noise": jnp.zeros(()),
        }
        params = _optimise(start, *train, n_iter=n_iter, lr=lr)
        chol, _, solved = _factorised(params, *train)
        return _Fit(
            params=params,
            x=train[0],
            real=train[2],
            chol=chol,
            solved=solved,
            mean=mean,
            spread=spread,
        )


def _mean_and_cross(
    fit: _Fit, points: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The model's mean at ``points``, and their prior covariance with it.

    Args:
        fit: The fitted model.
        points: Points in the unit cube, ``(n, n_params)``.

    Returns:
        The standardized mean of both noise-free outputs, ``(n * 2,)`` in
        the order of :func:`_prior`, and the prior covariance between
        ``points`` and the measured points, 0 against the padding.
    """
    cross = jnp.where(fit.real[None, :], _prior(fit.params, points, fit.x), 0.0)
    mean = jnp.tile(fit.params["mean"], len(points)) + cross @ fit.solved
    return mean, cross


@jax.jit
def _posterior_mean(fit: _Fit, points: jax.Array) -> jax.Array:
    """The model's standardized mean at ``points``; see _mean_and_cross."""
    return _mean_and_cross(fit, points)[0]


@jax.jit
def _draw(
    fit: _Fit,
    points: jax.Array,
    real: jax.Array,
    normals: jax.Array,
    jitter: float,
) -> tuple[jax.Array, jax.Array]:
    """One exact joint draw over ``points``, standardized.

    Args:
        fit: The fitted model.
        points: Candidate points, padded, ``(n, n_params)``.
        real: Which of their values are real.
        normals: Standard normals, ``(n * 2,)``.
        jitter: Added to the covariance's diagonal before it is factored.

    Returns:
        The draw, ``(n * 2,)`` in the order of :func:`_prior`, and whether
        the covariance factored.
    """
    mean, cross = _mean_and_cross(fit, points)
    explained = solve_triangular(fit.chol, cross.T, lower=True)
    covariance = _prior(fit.params, points, points) - explained.T @ explained
    factor = jnp.linalg.cholesky(
        _masked(covariance, real) + jitter * jnp.eye(len(real))
    )
    return mean + factor @ normals, jnp.isfinite(factor).all()


def _denoised(fit: _Fit, x: np.ndarray) -> np.ndarray:
    """The model's mean outcome at the measured points ``x``.

    Args:
        fit: The fitted model.
        x: The points it was fitted on, in the unit cube.

    Returns:
        Outcomes, ``(n, 2)``, in the outputs' units.
    """
    padded, _ = _padded(x, _FIT_BUCKET)
    with jax.enable_x64(True):
        mean = np.asarray(_posterior_mean(fit, jnp.asarray(padded)))
    standardized = mean[: len(x) * _N_OUTPUTS].reshape(len(x), _N_OUTPUTS)
    return standardized * fit.spread + fit.mean


def _thompson_sample(fit: _Fit, x: np.ndarray, seed: int) -> np.ndarray:
    """One joint draw of both noise-free outputs over the points ``x``.

    Drawn jointly, so nearby points get coherent values and the argmax
    over them is a Thompson sample. The draw is exact: the mean plus the
    Cholesky factor of the model's covariance over ``x`` times standard
    normals. Thousands of nearby points make that covariance nearly
    singular, so the smallest jitter on its diagonal that lets it factor
    is added first.

    Args:
        fit: The fitted model.
        x: Candidate points in the unit cube.
        seed: Seeds the draw.

    Returns:
        Sampled outcomes, ``(n, 2)``, in the outputs' units.

    Raises:
        RuntimeError: If the covariance does not factor even with the
            largest jitter.
    """
    n_values = len(x) * _N_OUTPUTS
    padded, real = _padded(x, _POOL_BUCKET)
    normals = np.zeros(len(real))
    normals[:n_values] = np.random.default_rng(seed).standard_normal(n_values)
    with jax.enable_x64(True):
        args = (jnp.asarray(padded), jnp.asarray(real), jnp.asarray(normals))
        for jitter in _DRAW_JITTER:
            values, factored = _draw(fit, *args, jitter)
            if bool(factored):
                break
        else:
            raise RuntimeError(
                "The model's covariance over the candidates does not factor, "
                f"even with a jitter of {_DRAW_JITTER[-1]}."
            )
        draw = np.asarray(values)[:n_values].reshape(len(x), _N_OUTPUTS)
    return draw * fit.spread + fit.mean


class BeaconSolver:
    """Fills the space of two outputs, one measurement at a time."""

    name: str = "beacon"

    def __init__(
        self, cfg: BeaconSolverConfig, admissible: Admissible | None = None
    ) -> None:
        """Stores the settings; the campaign runs in :meth:`run`.

        Args:
            cfg: The campaign's settings.
            admissible: Which grid points may be measured; every point
                when ``None``.
        """
        self.cfg = cfg
        self.admissible = admissible
        self.names = list(cfg.params)
        self.lows = np.array([float(cfg.params[n]["low"]) for n in self.names])
        self.highs = np.array(
            [float(cfg.params[n]["high"]) for n in self.names]
        )
        self.grids = [
            np.round(
                low
                + cfg.grid_step
                * np.arange(round((high - low) / cfg.grid_step) + 1),
                _GRID_DECIMALS,
            )
            for low, high in zip(self.lows, self.highs)
        ]

    def run(self, evaluator: Evaluator) -> SolverResult:
        """Measures the start, then BEACON's picks, until the budget.

        Stops early once no admissible point is left unmeasured.
        ``trials.jsonl`` is rewritten after every trial, so a campaign
        that stops keeps what it measured.

        Args:
            evaluator: Maps one point, ``{name: value}``, to its scores,
                which include the two outputs. Its ``last_status``, if
                any, is recorded on each trial.

        Returns:
            Every trial, no objective value, and the artifacts directory.

        Raises:
            RuntimeError: If fewer than two measurements have both
                outputs when the process must be fitted.
        """
        cfg = self.cfg
        cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        log_path = cfg.artifacts_dir / "trials.jsonl"
        trials: list[Trial] = []
        tested: set[tuple[int, ...]] = set()
        good_x: list[np.ndarray] = []
        good_y: list[list[float]] = []

        def measure(point: np.ndarray, extra: dict[str, Any]) -> None:
            params = {n: float(v) for n, v in zip(self.names, point)}
            scores = evaluator(params)
            trials.append(
                Trial(
                    trial_id=f"beacon_{len(trials):04d}",
                    params=params,
                    scores=scores,
                    extra={
                        **extra,
                        **dict(getattr(evaluator, "last_status", {})),
                    },
                )
            )
            tested.add(self._key(point))
            outcome = [scores.get(o) for o in cfg.outputs]
            if all(
                isinstance(v, int | float) and math.isfinite(v) for v in outcome
            ):
                good_x.append(self._unit(point))
                good_y.append([float(cast(float, v)) for v in outcome])
            write_trials_jsonl(log_path, trials)

        start = {
            "acquisition_mode": "init",
            "acquisition": None,
            "predicted": None,
            "n_candidates": None,
        }
        for point in self._start():
            measure(point, start)

        while len(trials) < cfg.budget:
            iteration = len(trials) + 1
            pool = self._pool(iteration, tested)
            if len(pool) == 0:
                break
            if len(good_x) < 2:
                raise RuntimeError(
                    "BEACON needs two measurements with both outputs to fit "
                    f"its model, got {len(good_x)}."
                )
            base = cfg.seed * _SEED_STRIDE + iteration
            x = np.array(good_x)
            fit = _fit(
                x,
                np.array(good_y),
                n_iter=cfg.gp_n_iter,
                lr=cfg.gp_lr,
                seed=base,
            )
            sampled = _thompson_sample(fit, self._unit(pool), seed=base + 1)
            novelty = novelty_score(
                sampled, _denoised(fit, x), fit.spread, cfg.novelty_k
            )
            best = int(np.argmax(novelty))
            measure(
                pool[best],
                {
                    "acquisition_mode": "novelty",
                    "acquisition": float(novelty[best]),
                    "predicted": dict(zip(cfg.outputs, sampled[best].tolist())),
                    "n_candidates": len(pool),
                },
            )

        return SolverResult(
            trials=trials, objective_value=None, artifacts_dir=cfg.artifacts_dir
        )

    def _start(self) -> np.ndarray:
        """``init_size`` distinct, admissible Latin-hypercube grid points.

        Returns:
            The start, ``(init_size, n_params)``.

        Raises:
            RuntimeError: If the box holds too few such points.
        """
        cfg = self.cfg
        kept: list[np.ndarray] = []
        seen: set[tuple[int, ...]] = set()
        for attempt in range(_LHS_MAX_ATTEMPTS):
            lhs = LatinHypercube(
                d=len(self.names), rng=np.random.default_rng(cfg.seed + attempt)
            )
            raw = scale(lhs.random(n=cfg.init_size), self.lows, self.highs)
            points = self._snap(raw)
            for point, ok in zip(points, self._admit(points)):
                key = self._key(point)
                if ok and key not in seen:
                    kept.append(point)
                    seen.add(key)
                if len(kept) == cfg.init_size:
                    return np.array(kept)
        raise RuntimeError(
            f"Could not place {cfg.init_size} distinct admissible start "
            f"points in {_LHS_MAX_ATTEMPTS} attempts."
        )

    def _pool(self, iteration: int, tested: set[tuple[int, ...]]) -> np.ndarray:
        """Random grid points for one pick, admissible and unmeasured.

        Args:
            iteration: The number of the point being picked.
            tested: The keys of every point measured so far.

        Returns:
            The candidates, ``(n, n_params)``; possibly empty.
        """
        rng = np.random.default_rng(
            np.random.SeedSequence([self.cfg.seed, iteration])
        )
        pool = np.column_stack(
            [
                rng.choice(grid, size=self.cfg.candidate_pool_size)
                for grid in self.grids
            ]
        )
        pool = np.unique(pool, axis=0)
        pool = pool[self._admit(pool)]
        fresh = np.array([self._key(p) not in tested for p in pool], dtype=bool)
        return pool[fresh] if len(pool) else pool

    def _admit(self, points: np.ndarray) -> np.ndarray:
        """Whether each point may be measured."""
        if self.admissible is None:
            return np.ones(len(points), dtype=bool)
        return np.asarray(self.admissible(points), dtype=bool)

    def _snap(self, points: np.ndarray) -> np.ndarray:
        """Each point moved to its nearest grid point, inside the box."""
        steps = np.round((points - self.lows) / self.cfg.grid_step)
        snapped = np.round(
            self.lows + steps * self.cfg.grid_step, _GRID_DECIMALS
        )
        return np.clip(snapped, self.lows, self.highs)

    def _key(self, point: np.ndarray) -> tuple[int, ...]:
        """A point's grid indices, which name it whatever its float error."""
        steps = np.round((point - self.lows) / self.cfg.grid_step)
        return tuple(int(s) for s in steps)

    def _unit(self, points: np.ndarray) -> np.ndarray:
        """Points mapped from their box to the unit cube."""
        return (points - self.lows) / (self.highs - self.lows)

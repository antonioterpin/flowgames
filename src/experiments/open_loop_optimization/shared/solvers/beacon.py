"""BEACON novelty search over one or more measured outputs.

BEACON (Tang, Chakrabarty & Paulson, "BEACON: a Bayesian optimization
inspired strategy for efficient novelty search", Digital Discovery, 2026)
selects measurements to explore the range of achievable outcomes.

After evaluating an initial Latin-hypercube sample, each iteration:

1. Fits a Gaussian process to all configured outputs of valid measurements.
   The model uses a Matern-5/2 kernel with one lengthscale per parameter
   and a learned output covariance with rank-one and diagonal terms.
2. Estimates denoised outcomes using the posterior mean at measured points.
3. Draws ``candidate_pool_size`` random grid points, removes inadmissible
   and previously measured points, then samples all outputs jointly
   from the posterior at the remaining candidates.
4. Evaluates the candidate with the largest mean distance to its
   ``novelty_k`` nearest denoised outcomes. Distances are scaled by the
   standard deviation of each measured output.

An optional objective maps each output vector to a scalar to maximize.
Objective searches add local candidates around the best measured points and
choose the highest-scoring posterior sample. Output dimensionality remains
independent of the objective.

Fitting and sampling use JAX float64 within local precision contexts.
Each parameter is restricted to a bounded grid, and points are evaluated
at most once. Evaluations missing a finite value for any configured
output are logged but excluded from the model. The solver accepts any
evaluator for simulation or hardware through the shared solver registry.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, cast

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.linalg import cho_solve, solve_triangular
from scipy.stats.qmc import LatinHypercube, scale

from experiments.open_loop_optimization.shared.solvers._io import (
    log_trials,
)
from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    Params,
    SolverResult,
    TeamScores,
    Trial,
)
from experiments.shared.composition import load_shared_config

Admissible = Callable[[np.ndarray], np.ndarray]
"""Map points of shape ``(n, n_params)`` to a boolean admissibility mask."""

_DEFAULTS = load_shared_config("beacon")


@dataclass(frozen=True)
class BeaconNumerics:
    """Numerical settings loaded from the shared BEACON configuration."""

    lhs_max_attempts: int = _DEFAULTS["numerics"]["lhs_max_attempts"]
    seed_stride: int = _DEFAULTS["numerics"]["seed_stride"]
    min_spread: float = _DEFAULTS["numerics"]["min_spread"]
    grid_decimals: int = _DEFAULTS["numerics"]["grid_decimals"]
    noise_floor: float = _DEFAULTS["numerics"]["noise_floor"]
    draw_jitter: tuple[float, ...] = tuple(_DEFAULTS["numerics"]["draw_jitter"])
    fit_bucket: int = _DEFAULTS["numerics"]["fit_bucket"]
    pool_bucket: int = _DEFAULTS["numerics"]["pool_bucket"]

    def __post_init__(self) -> None:
        """Reject invalid counts, tolerances and factorization settings."""
        for name in (
            "lhs_max_attempts",
            "seed_stride",
            "fit_bucket",
            "pool_bucket",
        ):
            if (
                not isinstance(getattr(self, name), int)
                or getattr(self, name) < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")
        if not isinstance(self.grid_decimals, int) or self.grid_decimals < 0:
            raise ValueError("grid_decimals must be a nonnegative integer.")
        for name in ("min_spread", "noise_floor"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not self.draw_jitter or any(
            not np.isfinite(v) or v <= 0 for v in self.draw_jitter
        ):
            raise ValueError("draw_jitter must contain finite positive values.")


_NUMERICS = BeaconNumerics()

# Latin hypercube, or independent uniform draws of each grid value.
_INIT_SAMPLERS: frozenset[str] = frozenset({"lhs", "grid_uniform"})


@dataclass
class BeaconSolverConfig:
    """Settings for :class:`BeaconSolver`.

    Attributes:
        params: Parameter bounds, ``{name: {"low": ..., "high": ...}}``,
            in the order points are given to the evaluator.
        outputs: Nonempty, distinct score names returned by the evaluator,
            such as ``["drag_mn"]`` or ``["lift_mn", "drag_mn"]``. Their
            order defines the output coordinates of the model.
        artifacts_dir: Run directory containing the recorded trials.
        budget: Maximum number of evaluations, including the initial sample.
        init_size: Number of initial evaluations.
        init_sampler: How the initial points are drawn: ``lhs``, a Latin
            hypercube, or ``grid_uniform``, every grid value of every
            parameter equally likely and independent. With ``init_size``
            equal to ``budget``, ``grid_uniform`` is a random search.
        candidate_pool_size: Random grid points drawn per iteration.
        novelty_k: Nearest denoised outcomes used to compute novelty.
        gp_n_iter: Adam steps per Gaussian process fit.
        gp_lr: Adam's learning rate.
        grid_step: Grid spacing, the same for every parameter.
        seed: Random seed for initialization, fitting and sampling.
        numerics: Padding sizes, sampling limits and numerical tolerances.
        local_centres: Best measured points used for objective-search neighbors.
    """

    params: dict[str, dict[str, float]]
    outputs: list[str]
    artifacts_dir: Path
    budget: int = _DEFAULTS["budget"]
    init_size: int = _DEFAULTS["init_size"]
    init_sampler: str = _DEFAULTS["init_sampler"]
    candidate_pool_size: int = _DEFAULTS["candidate_pool_size"]
    novelty_k: int = _DEFAULTS["novelty_k"]
    gp_n_iter: int = _DEFAULTS["gp_n_iter"]
    gp_lr: float = _DEFAULTS["gp_lr"]
    grid_step: float = _DEFAULTS["grid_step"]
    seed: int = _DEFAULTS["seed"]
    local_centres: int = _DEFAULTS["local_centres"]

    numerics: BeaconNumerics = field(default_factory=BeaconNumerics)

    def __post_init__(self) -> None:
        """Validate solver settings.

        Raises:
            ValueError: If output names are empty, invalid or repeated,
                parameter bounds are empty or misaligned with the grid,
                ``init_size`` is outside ``[2, budget]``, ``init_sampler``
                is unknown, or a count or rate is nonpositive.
        """
        if isinstance(self.numerics, dict):
            self.numerics = BeaconNumerics(**self.numerics)
        if (
            not self.outputs
            or isinstance(self.outputs, str)
            or any(
                not isinstance(name, str) or not name.strip()
                for name in self.outputs
            )
        ):
            raise ValueError(
                "outputs must contain at least one nonempty score name."
            )
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError("outputs must contain unique score names.")
        self._validate_grid()
        self._validate_counts()
        if self.init_sampler not in _INIT_SAMPLERS:
            raise ValueError(
                f"init_sampler must be one of {sorted(_INIT_SAMPLERS)}, "
                f"got {self.init_sampler!r}."
            )
        if not np.isfinite(self.gp_lr) or self.gp_lr <= 0:
            raise ValueError(
                f"gp_lr must be finite and positive, got {self.gp_lr}."
            )

    def _validate_grid(self) -> None:
        """Require finite, increasing bounds aligned with the grid spacing."""
        if not self.params:
            raise ValueError("BEACON needs at least one parameter.")
        if not np.isfinite(self.grid_step) or self.grid_step <= 0:
            raise ValueError(
                f"grid_step must be finite and positive, got {self.grid_step}."
            )
        for name, box in self.params.items():
            low, high = float(box["low"]), float(box["high"])
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError(
                    f"{name}: bounds must be finite and low below high, "
                    f"got {low} and {high}."
                )
            steps = (high - low) / self.grid_step
            if not np.isfinite(steps) or not np.isclose(
                steps, round(steps), rtol=1e-9, atol=1e-9
            ):
                raise ValueError(
                    f"{name}: [{low}, {high}] is not a whole number of grid "
                    f"steps of {self.grid_step}."
                )

    def _validate_counts(self) -> None:
        """Require integer evaluation counts and a reproducible seed."""
        for name in (
            "budget",
            "init_size",
            "novelty_k",
            "candidate_pool_size",
            "gp_n_iter",
            "local_centres",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"{name} must be a positive integer, got {value}."
                )
        if not 2 <= self.init_size <= self.budget:
            raise ValueError(
                f"init_size must be between 2 and budget ({self.budget}), "
                f"got {self.init_size}."
            )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer.")


def novelty_score(
    sampled: np.ndarray, archive: np.ndarray, spread: np.ndarray, k: int
) -> np.ndarray:
    """Compute mean distance to the ``k`` nearest archived outcomes.

    Args:
        sampled: Sampled outcomes, shape ``(n, n_outputs)``.
        archive: Reference outcomes, shape ``(m, n_outputs)``; BEACON uses
            denoised estimates at the measured points.
        spread: Standard deviation of each output, used to scale distances.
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
    # Avoid the infinite square-root gradient at zero.
    scaled = np.sqrt(5.0) * jnp.sqrt(jnp.maximum(squared, 1e-30))
    return (1.0 + scaled + scaled**2 / 3.0) * jnp.exp(-scaled)


def _prior(params: _Params, x1: jax.Array, x2: jax.Array) -> jax.Array:
    """Joint output prior covariance between two sets of points.

    Args:
        params: The model's parameters.
        x1: Points, ``(n1, n_params)``.
        x2: Points, ``(n2, n_params)``.

    Returns:
        The covariance, ``(n1 * n_outputs, n2 * n_outputs)``, with each
        point's outputs adjacent in the flattened order.
    """
    factor = params["output_factor"]
    outputs = factor @ factor.T + jnp.diag(
        jax.nn.softplus(params["raw_output_var"])
    )
    lengthscale = jax.nn.softplus(params["raw_lengthscale"])
    return jnp.kron(_matern52(x1, x2, lengthscale), outputs)


def _noise(params: _Params, n: int, noise_floor: float) -> jax.Array:
    """Combine per-output and shared measurement noise variances.

    Args:
        params: The model's parameters.
        n: Measured points.
        noise_floor: Minimum noise variance.

    Returns:
        The variances, ``(n * n_outputs,)``, in the order of :func:`_prior`.
    """
    per_output = jax.nn.softplus(params["raw_output_noise"]) + noise_floor
    shared = jax.nn.softplus(params["raw_noise"]) + noise_floor
    return jnp.tile(per_output, n) + shared


def _padded(values: np.ndarray, bucket: int) -> tuple[np.ndarray, np.ndarray]:
    """Pad rows with zeros to the next multiple of ``bucket``.

    Args:
        values: One row per point.
        bucket: Row-count multiple used for padding.

    Returns:
        Padded rows and a boolean mask of shape ``(n_padded,)`` identifying
        real rows. Model operations repeat this mask for each output.
    """
    size = bucket * ((len(values) + bucket - 1) // bucket)
    padding = np.zeros((size - len(values), *values.shape[1:]))
    real = np.arange(size) < len(values)
    return np.concatenate([values, padding]), real


def _masked(covariance: jax.Array, real: jax.Array) -> jax.Array:
    """Replace covariance rows and columns for padding with identity entries.

    Padding follows the observations, so the Cholesky factor contains
    the observation factor followed by an identity block.

    Args:
        covariance: Covariance matrix including padded values.
        real: Boolean mask identifying unpadded output values.

    Returns:
        The masked covariance.
    """
    both = real[:, None] & real[None, :]
    return jnp.where(both, covariance, jnp.eye(len(real)))


def _factorised(
    params: _Params,
    x: jax.Array,
    y: jax.Array,
    real: jax.Array,
    noise_floor: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Factor the observation covariance and solve for the residual weights.

    Args:
        params: The model's parameters.
        x: Measured points, padded, ``(n, n_params)``.
        y: Their standardized outcomes, padded, ``(n, n_outputs)``.
        real: Boolean mask identifying unpadded output values.
        noise_floor: Minimum noise variance.

    Returns:
        The Cholesky factor, mean residuals with zeros at padded entries,
        and the solution of the covariance system for those residuals.
    """
    covariance = _prior(params, x, x) + jnp.diag(
        _noise(params, len(x), noise_floor)
    )
    chol = jnp.linalg.cholesky(_masked(covariance, real))
    residual = jnp.where(real, (y - params["mean"]).reshape(-1), 0.0)
    return chol, residual, cho_solve((chol, True), residual)


def _loss(
    params: _Params,
    x: jax.Array,
    y: jax.Array,
    real: jax.Array,
    noise_floor: float,
) -> jax.Array:
    """The negative log marginal likelihood, per measured value.

    Args:
        params: The model's parameters.
        x: Measured points, padded, ``(n, n_params)``.
        y: Their standardized outcomes, padded, ``(n, n_outputs)``.
        real: Boolean mask identifying unpadded output values.
        noise_floor: Minimum noise variance.

    Returns:
        The loss, a scalar.
    """
    chol, residual, solved = _factorised(params, x, y, real, noise_floor)
    count = real.sum()
    log_likelihood = (
        -0.5 * residual @ solved
        - jnp.log(jnp.diag(chol)).sum()
        - 0.5 * count * np.log(2.0 * np.pi)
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
    noise_floor: float,
) -> _Params:
    """Minimize negative log marginal likelihood with ``n_iter`` Adam steps.

    Args:
        params: The starting parameters.
        x: Measured points, padded, ``(n, n_params)``.
        y: Their standardized outcomes, padded, ``(n, n_outputs)``.
        real: Boolean mask identifying unpadded output values.
        n_iter: Adam steps.
        lr: Adam's learning rate.
        noise_floor: Minimum noise variance.

    Returns:
        The fitted parameters.
    """
    optimiser = optax.adam(lr)

    def step(
        _: int, carry: tuple[_Params, optax.OptState]
    ) -> tuple[_Params, optax.OptState]:
        current, state = carry
        gradient = jax.grad(_loss)(current, x, y, real, noise_floor)
        updates, state = optimiser.update(gradient, state)
        return cast(_Params, optax.apply_updates(current, updates)), state

    fitted, _ = jax.lax.fori_loop(
        0, n_iter, step, (params, optimiser.init(params))
    )
    return fitted


class _Fit(NamedTuple):
    """Fitted model parameters, cached factors and output scaling.

    Attributes:
        params: The fitted parameters.
        x: The measured points, padded.
        real: Boolean mask identifying unpadded output values.
        chol: The Cholesky factor of their covariance.
        solved: Solution of the covariance system for the residuals.
        mean: Each output's mean, in its units.
        spread: Output standard deviations, with 1 for near-constant outputs.
    """

    params: _Params
    x: jax.Array
    real: jax.Array
    chol: jax.Array
    solved: jax.Array
    mean: np.ndarray
    spread: np.ndarray


def _fit(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_iter: int,
    lr: float,
    seed: int,
    numerics: BeaconNumerics = _NUMERICS,
) -> _Fit:
    """Fit the model by maximizing its marginal likelihood.

    Each lengthscale, output variance and noise starts at ``softplus(0)``,
    each output's mean at 0, and the outputs' covariance factor at random.

    Args:
        x: Measured points in the unit cube, ``(n, n_params)``.
        y: Their outcomes, ``(n, n_outputs)``.
        n_iter: Adam steps.
        lr: Adam's learning rate.
        seed: Random seed for the output covariance factor.
        numerics: Padding, standardization and noise settings.

    Returns:
        Fitted parameters, cached covariance factors and output scaling
        computed from ``y``.
    """
    n_outputs = y.shape[1]
    mean = y.mean(axis=0)
    spread = np.where(y.std(axis=0) < numerics.min_spread, 1.0, y.std(axis=0))
    factor = np.random.default_rng(seed).standard_normal((n_outputs, 1))
    padded_x, real = _padded(x, numerics.fit_bucket)
    padded_y, _ = _padded((y - mean) / spread, numerics.fit_bucket)
    real = np.repeat(real, n_outputs)
    with jax.enable_x64(True):
        train = (
            jnp.asarray(padded_x),
            jnp.asarray(padded_y),
            jnp.asarray(real),
        )
        start: _Params = {
            "mean": jnp.zeros(n_outputs),
            "raw_lengthscale": jnp.zeros(x.shape[1]),
            "output_factor": jnp.asarray(factor),
            "raw_output_var": jnp.zeros(n_outputs),
            "raw_output_noise": jnp.zeros(n_outputs),
            "raw_noise": jnp.zeros(()),
        }
        params = _optimise(
            start,
            *train,
            n_iter=n_iter,
            lr=lr,
            noise_floor=numerics.noise_floor,
        )
        chol, _, solved = _factorised(
            params, *train, noise_floor=numerics.noise_floor
        )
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
    """Compute posterior means and cross-covariance with training points.

    Args:
        fit: The fitted model.
        points: Points in the unit cube, ``(n, n_params)``.

    Returns:
        The standardized mean of all noise-free outputs, ``(n * n_outputs,)`` in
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
    """Draw a joint posterior sample in standardized output units.

    Args:
        fit: The fitted model.
        points: Candidate points, padded, ``(n, n_params)``.
        real: Boolean mask identifying unpadded output values.
        normals: Standard normals, ``(n * n_outputs,)``.
        jitter: Value added to the covariance diagonal before factorization.

    Returns:
        The sample, ``(n * n_outputs,)`` in the order of :func:`_prior`, and
        whether Cholesky factorization succeeded.
    """
    mean, cross = _mean_and_cross(fit, points)
    explained = solve_triangular(fit.chol, cross.T, lower=True)
    covariance = _prior(fit.params, points, points) - explained.T @ explained
    factor = jnp.linalg.cholesky(
        _masked(covariance, real) + jitter * jnp.eye(len(real))
    )
    return mean + factor @ normals, jnp.isfinite(factor).all()


def _denoised(
    fit: _Fit, x: np.ndarray, numerics: BeaconNumerics = _NUMERICS
) -> np.ndarray:
    """Return posterior mean outcomes at the measured points ``x``.

    Args:
        fit: The fitted model.
        x: The points it was fitted on, in the unit cube.
        numerics: Training-array padding settings.

    Returns:
        Outcomes, ``(n, n_outputs)``, in the outputs' units.
    """
    padded, _ = _padded(x, numerics.fit_bucket)
    with jax.enable_x64(True):
        mean = np.asarray(_posterior_mean(fit, jnp.asarray(padded)))
    n_outputs = len(fit.mean)
    standardized = mean[: len(x) * n_outputs].reshape(len(x), n_outputs)
    return standardized * fit.spread + fit.mean


def _thompson_sample(
    fit: _Fit, x: np.ndarray, seed: int, numerics: BeaconNumerics = _NUMERICS
) -> np.ndarray:
    """Sample all latent outputs jointly at the candidate points ``x``.

    Joint sampling preserves posterior correlations between candidates.
    Samples use the posterior mean and a Cholesky factor of the full
    posterior covariance. Closely spaced candidates can make this matrix
    nearly singular, so diagonal jitter is increased until factorization
    succeeds.

    Args:
        fit: The fitted model.
        x: Candidate points in the unit cube.
        seed: Random seed for sampling.
        numerics: Candidate padding and factorization jitter.

    Returns:
        Sampled outcomes, ``(n, n_outputs)``, in the outputs' units.

    Raises:
        RuntimeError: If the covariance does not factor even with the
            largest jitter.
    """
    n_outputs = len(fit.mean)
    n_values = len(x) * n_outputs
    padded, real = _padded(x, numerics.pool_bucket)
    real = np.repeat(real, n_outputs)
    normals = np.zeros(len(real))
    normals[:n_values] = np.random.default_rng(seed).standard_normal(n_values)
    with jax.enable_x64(True):
        args = (jnp.asarray(padded), jnp.asarray(real), jnp.asarray(normals))
        for jitter in numerics.draw_jitter:
            values, factored = _draw(fit, *args, jitter)
            if bool(factored):
                break
        else:
            raise RuntimeError(
                "The model's covariance over the candidates does not factor, "
                f"even with a jitter of {numerics.draw_jitter[-1]}."
            )
        draw = np.asarray(values)[:n_values].reshape(len(x), n_outputs)
    return draw * fit.spread + fit.mean


@dataclass(frozen=True)
class Proposal:
    """A candidate awaiting evaluation, independent of experiment execution."""

    trial_id: str
    params: Params
    extra: dict[str, Any]


def observe(
    proposal: Proposal, scores: TeamScores, status: dict[str, Any] | None = None
) -> Trial:
    """Combine a proposal with its measured scores.

    Args:
        proposal: Candidate returned by ``suggest``.
        scores: Named evaluator outputs.
        status: Optional evaluation metadata.

    Returns:
        A completed trial to include in subsequent suggestion history.
    """
    return Trial(
        proposal.trial_id,
        dict(proposal.params),
        dict(scores),
        {**proposal.extra, **(status or {})},
    )


Objective = Callable[[np.ndarray], np.ndarray]


class BeaconSolver:
    """Select sequential measurements to explore the configured output space."""

    name: str = "beacon"

    def __init__(
        self,
        cfg: BeaconSolverConfig,
        admissible: Admissible | None = None,
        *,
        logger: gg.GogglesLogger | None = None,
        objective: Objective | None = None,
        objective_name: str = "objective",
        start: Sequence[Trial] = (),
    ) -> None:
        """Store the configuration and construct the parameter grids.

        Args:
            cfg: Solver configuration.
            admissible: Which grid points may be measured; every point
                when ``None``.
            objective: Map output vectors to scalar scores to maximize;
                use novelty when omitted.
            objective_name: Acquisition label for objective-based proposals.
            start: Earlier trials used for fitting, excluded from the
                new budget. Each must be admissible.
            logger: Destination for trial metrics and artifacts. Handlers
                are configured by the caller.
        """
        self.cfg = cfg
        self.trials: list[Trial] = []
        self.admissible = admissible
        self.objective = objective
        self.objective_name = objective_name
        self.logger = (
            logger
            if logger is not None
            else gg.get_logger(
                __name__,
                scope="flowgames.experiments.open_loop_optimization",
                with_metrics=True,
            )
        )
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
                self.cfg.numerics.grid_decimals,
            )
            for low, high in zip(self.lows, self.highs)
        ]

        self.start = tuple(sorted(start, key=lambda trial: trial.trial_id))
        for trial in self.start:
            if set(trial.params) != set(self.names):
                raise ValueError(
                    "Warm-start parameters must match the search parameters."
                )
            point = np.array(
                [trial.params[name] for name in self.names], dtype=float
            )
            if (
                not np.isfinite(point).all()
                or np.any(point < self.lows)
                or np.any(point > self.highs)
                or not self._admit(point[None, :])[0]
            ):
                raise ValueError(
                    f"Warm-start trial {trial.trial_id} is outside "
                    "the search constraints."
                )

    def suggest(
        self, trials: Sequence[Trial], pending: Sequence[Proposal] = ()
    ) -> Proposal | None:
        """Select a candidate from completed trials and pending proposals.

        Given the same configuration and history, it returns the same
        proposal. Pending points count toward the budget and cannot be
        suggested again. Initial measurements must finish before model-based
        selection can begin.

        Args:
            trials: All completed evaluations, in any completion order.
            pending: Proposals dispatched but not yet observed.

        Returns:
            A proposal, or None when the budget is allocated, no sampled
            candidates remain, or initial measurements are still pending.

        Raises:
            RuntimeError: If the completed initial sample has fewer than two
                complete finite output vectors, or initial sampling fails.
        """
        cfg = self.cfg
        count = len(trials) + len(pending)
        if count >= cfg.budget:
            return None
        history = (*self.start, *trials)
        iteration = len(self.start) + count + 1
        tested = {
            self._key(np.array([t.params[n] for n in self.names]))
            for t in (*history, *pending)
        }
        extra: dict[str, Any] = {
            "acquisition_mode": "init",
            "acquisition": None,
            "predicted": None,
            "n_candidates": None,
        }
        if not self.start and count < cfg.init_size:
            point = next(p for p in self._start() if self._key(p) not in tested)
        else:
            if any(p.extra["acquisition_mode"] == "init" for p in pending):
                return None
            pool = self._pool(iteration, tested)
            good = [
                t
                for t in sorted(history, key=lambda t: t.trial_id)
                if all(
                    isinstance(t.scores.get(o), int | float)
                    and np.isfinite(t.scores[o])
                    for o in cfg.outputs
                )
            ]
            if len(good) < 2:
                raise RuntimeError(
                    "BEACON needs two measurements with all outputs to fit "
                    f"its model, got {len(good)}."
                )
            points = np.array([[t.params[n] for n in self.names] for t in good])
            x = self._unit(points)
            y = np.array([[t.scores[o] for o in cfg.outputs] for t in good])
            if self.objective is not None:
                pool = self._with_neighbours(
                    self.objective, pool, iteration, points, y.tolist(), tested
                )
            if not len(pool):
                return None
            base = cfg.seed * cfg.numerics.seed_stride + iteration
            fit = _fit(
                x,
                y,
                n_iter=cfg.gp_n_iter,
                lr=cfg.gp_lr,
                seed=base,
                numerics=cfg.numerics,
            )
            sampled = _thompson_sample(
                fit, self._unit(pool), seed=base + 1, numerics=cfg.numerics
            )
            if self.objective is None:
                scores = novelty_score(
                    sampled,
                    _denoised(fit, x, cfg.numerics),
                    fit.spread,
                    cfg.novelty_k,
                )
                extra = {"acquisition_mode": "novelty"}
            else:
                scores = np.asarray(self.objective(sampled), dtype=float)
                if (
                    scores.shape != (len(pool),)
                    or not np.isfinite(scores).all()
                ):
                    raise ValueError(
                        "objective must return one finite score per outcome."
                    )
                extra = {
                    "acquisition_mode": self.objective_name,
                    "best_by_mean": self._best_by_mean(
                        self.objective, fit, x, points
                    ),
                }
            best = int(np.argmax(scores))
            point = pool[best]
            extra = {
                **extra,
                "acquisition": float(scores[best]),
                "predicted": dict(zip(cfg.outputs, sampled[best].tolist())),
                "n_candidates": len(pool),
            }
        return Proposal(
            f"{self._prefix}_{count:04d}",
            {n: float(v) for n, v in zip(self.names, point)},
            extra,
        )

    def run(self, evaluator: Evaluator) -> SolverResult:
        """Adapt suggestion and observation to the shared solver interface.

        Args:
            evaluator: Evaluate one proposal and return its named scores.
                Optional ``last_status`` metadata is recorded with each trial.

        Returns:
            Completed trials and their artifact directory, with no scalar
            objective value. Each trial is saved before the next suggestion.
        """
        started = time.monotonic()
        self.cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.trials = []
        trials = self.trials
        while (proposal := self.suggest(trials)) is not None:
            trial = observe(
                proposal,
                evaluator(proposal.params),
                dict(getattr(evaluator, "last_status", {})),
            )
            trials.append(trial)
            step = len(trials)
            self.logger.dictionary("parameters", trial.params, step=step)
            self.logger.dictionary("scores", trial.scores, step=step)
            self.logger.dictionary(
                "search", {"elapsed_s": time.monotonic() - started}, step=step
            )
            if trial.extra.get("acquisition") is not None:
                self.logger.dictionary(
                    "acquisition",
                    {
                        trial.extra["acquisition_mode"]: trial.extra[
                            "acquisition"
                        ],
                        "candidates": trial.extra["n_candidates"],
                    },
                    step=step,
                )
            log_trials([trial], destination=self.logger, start_step=step)
            self.logger.info(f"Completed evaluation {step}/{self.cfg.budget}.")
        return SolverResult(
            trials=trials,
            objective_value=None,
            artifacts_dir=self.cfg.artifacts_dir,
        )

    @property
    def _prefix(self) -> str:
        """The trials' ids' prefix: BEACON's, or its objective's."""
        return self.name if self.objective is None else self.objective_name

    def _best_by_mean(
        self,
        objective: Objective,
        fit: _Fit,
        x: np.ndarray,
        points: np.ndarray,
    ) -> dict[str, Any]:
        """Select the measured point with the highest posterior-mean objective.

        Args:
            objective: The search's objective.
            fit: The fitted model.
            x: The measured points it was fitted on, in the unit cube.
            points: The same points, in their box.

        Returns:
            The point (``params``) and its score by the mean
            (``objective``).
        """
        by_mean = np.asarray(
            objective(_denoised(fit, x, self.cfg.numerics)), dtype=float
        )
        leader = int(np.argmax(by_mean))
        return {
            "params": {n: float(v) for n, v in zip(self.names, points[leader])},
            "objective": float(by_mean[leader]),
        }

    def _with_neighbours(
        self,
        objective: Objective,
        pool: np.ndarray,
        iteration: int,
        points: np.ndarray,
        outcomes: list[list[float]],
        tested: set[tuple[int, ...]],
    ) -> np.ndarray:
        """The pool, plus the grid neighbours of the best measured points.

        For each of the ``local_centres`` best points by their measured
        score: each parameter one grid step either way, and at either end
        of its box; plus as many random nudges, each parameter moved up to
        two steps. Only admissible, unmeasured ones are added, so a search
        can walk to an optimum on the box's edge, which random grid points
        seldom reach.

        Args:
            objective: The search's objective.
            pool: The pick's random candidates.
            iteration: The number of the point being picked.
            points: The measured points with all outputs, in their box.
            outcomes: Their outputs.
            tested: The keys of every point measured so far.

        Returns:
            The candidates, ``(n, n_params)``, each once.
        """
        scores = np.asarray(objective(np.array(outcomes)), dtype=float)
        centres = points[np.argsort(scores)[::-1][: self.cfg.local_centres]]
        step = self.cfg.grid_step
        moves = []
        for centre in centres:
            for i in range(len(self.names)):
                for value in (
                    centre[i] - step,
                    centre[i] + step,
                    self.lows[i],
                    self.highs[i],
                ):
                    moved = centre.copy()
                    moved[i] = value
                    moves.append(moved)
        rng = np.random.default_rng(
            np.random.SeedSequence([self.cfg.seed, iteration, 1])
        )
        nudges = centres.repeat(len(moves) // max(len(centres), 1), axis=0)
        nudges = nudges + step * rng.integers(-2, 3, size=nudges.shape)
        near = self._snap(np.vstack([np.array(moves), nudges]))
        near = np.unique(near, axis=0)
        near = near[self._admit(near)]
        fresh = np.array([self._key(p) not in tested for p in near], dtype=bool)
        near = near[fresh] if len(near) else near
        candidates = np.vstack([pool, near]) if len(pool) else near
        return np.unique(candidates, axis=0) if len(candidates) else candidates

    def _start(self) -> np.ndarray:
        """Generate distinct admissible initial points.

        A Latin hypercube, snapped to the grid, or, with ``grid_uniform``,
        independent draws of each parameter's grid values, as the candidate
        pool draws them.

        Returns:
            Initial points, shape ``(init_size, n_params)``.

        Raises:
            RuntimeError: If sampling does not yield enough distinct
                admissible points within the attempt limit.
        """
        cfg = self.cfg
        kept: list[np.ndarray] = []
        seen: set[tuple[int, ...]] = set()
        for attempt in range(cfg.numerics.lhs_max_attempts):
            rng = np.random.default_rng(cfg.seed + attempt)
            if cfg.init_sampler == "grid_uniform":
                points = np.column_stack(
                    [
                        rng.choice(grid, size=cfg.init_size)
                        for grid in self.grids
                    ]
                )
            else:
                lhs = LatinHypercube(d=len(self.names), rng=rng)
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
            f"points in {cfg.numerics.lhs_max_attempts} attempts."
        )

    def _pool(self, iteration: int, tested: set[tuple[int, ...]]) -> np.ndarray:
        """Sample admissible grid candidates that have not been measured.

        Args:
            iteration: Current evaluation number, used to seed sampling.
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
        """Snap points to the nearest grid values within parameter bounds."""
        steps = np.round((points - self.lows) / self.cfg.grid_step)
        snapped = np.round(
            self.lows + steps * self.cfg.grid_step,
            self.cfg.numerics.grid_decimals,
        )
        return np.clip(snapped, self.lows, self.highs)

    def _key(self, point: np.ndarray) -> tuple[int, ...]:
        """Return integer grid indices, allowing for floating-point error."""
        steps = np.round((point - self.lows) / self.cfg.grid_step)
        return tuple(int(s) for s in steps)

    def _unit(self, points: np.ndarray) -> np.ndarray:
        """Map parameter values to the unit cube using their bounds."""
        return (points - self.lows) / (self.highs - self.lows)

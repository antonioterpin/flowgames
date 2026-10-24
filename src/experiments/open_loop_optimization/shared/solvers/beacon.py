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

Every point lies on a grid over the named parameters' box, and none is
measured twice. The evaluator returns the two outputs under the names
``outputs`` gives; a measurement without both, finite, is recorded but
kept out of the model. The solver is built in code with its evaluator,
which measures one point at a time in a running session, so it is not in
the subprocess-per-trial registry.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import gpytorch
import numpy as np
import torch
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


class _TwoOutputGP(gpytorch.models.ExactGP):
    """Both outputs: Matern-5/2 (one lengthscale per parameter) x rank-1."""

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.MultitaskGaussianLikelihood,
    ) -> None:
        """Builds the mean and covariance over the training data.

        Args:
            train_x: Training points in the unit cube, ``(n, n_params)``.
            train_y: Standardized training outcomes, ``(n, 2)``.
            likelihood: The likelihood this model is paired with.
        """
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=_N_OUTPUTS
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.MaternKernel(
                nu=2.5, ard_num_dims=train_x.shape[-1]
            ),
            num_tasks=_N_OUTPUTS,
            rank=1,
        )

    def forward(
        self, x: torch.Tensor
    ) -> gpytorch.distributions.MultitaskMultivariateNormal:
        """The prior over both outputs at ``x``.

        Args:
            x: Points in the unit cube.

        Returns:
            The joint prior of both outputs at ``x``.
        """
        return gpytorch.distributions.MultitaskMultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def _tensor(x: np.ndarray) -> torch.Tensor:
    """``x`` as a float64 tensor, for the process.

    Args:
        x: An array.

    Returns:
        The tensor.
    """
    # torch builds its __all__ at runtime, which pyright cannot follow.
    return torch.from_numpy(  # pyright: ignore[reportPrivateImportUsage]
        np.ascontiguousarray(x, dtype=np.float64)
    )


@dataclass(frozen=True)
class _Fit:
    """A fitted process and how its outcomes were standardized."""

    model: _TwoOutputGP
    likelihood: gpytorch.likelihoods.MultitaskGaussianLikelihood
    mean: np.ndarray
    spread: np.ndarray


def _fit(
    x: np.ndarray, y: np.ndarray, *, n_iter: int, lr: float, seed: int
) -> _Fit:
    """Fits the process by maximizing its marginal likelihood.

    Args:
        x: Measured points in the unit cube, ``(n, n_params)``.
        y: Their outcomes, ``(n, 2)``.
        n_iter: Adam steps.
        lr: Adam's learning rate.
        seed: Seeds torch, since the output covariance starts random.

    Returns:
        The fitted model and likelihood, in eval mode, and the outcomes'
        mean and spread, recomputed from ``y``.
    """
    torch.manual_seed(seed)
    train_x = _tensor(x)
    mean = y.mean(axis=0)
    spread = np.where(y.std(axis=0) < _MIN_SPREAD, 1.0, y.std(axis=0))
    train_y = _tensor((y - mean) / spread)

    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=_N_OUTPUTS, rank=0
    )
    model = _TwoOutputGP(train_x, train_y, likelihood)
    model.double()
    likelihood.double()
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for _ in range(n_iter):
        optimizer.zero_grad()
        loss = -cast(torch.Tensor, mll(model(train_x), train_y))
        loss.backward()
        optimizer.step()
    model.eval()
    likelihood.eval()
    return _Fit(model=model, likelihood=likelihood, mean=mean, spread=spread)


def _denoised(fit: _Fit, x: np.ndarray) -> np.ndarray:
    """The process's mean outcome at the measured points ``x``.

    Args:
        fit: The fitted process.
        x: The points it was fitted on, in the unit cube.

    Returns:
        Outcomes, ``(n, 2)``, in the outputs' units.
    """
    with (
        torch.no_grad(),
        gpytorch.settings.fast_pred_var(),
        # Querying at the training points on purpose: that is the
        # denoising, which gpytorch's debug check would warn about.
        gpytorch.settings.debug(False),
    ):
        predicted = fit.likelihood(fit.model(_tensor(x)))
        mean = cast(torch.Tensor, predicted.mean).numpy()
    return mean * fit.spread + fit.mean


def _thompson_sample(fit: _Fit, x: np.ndarray, seed: int) -> np.ndarray:
    """One joint draw of both noise-free outputs over the points ``x``.

    Drawn jointly, so nearby points get coherent values and the argmax
    over them is a Thompson sample.

    Args:
        fit: The fitted process.
        x: Candidate points in the unit cube.
        seed: Seeds the draw.

    Returns:
        Sampled outcomes, ``(n, 2)``, in the outputs' units.
    """
    torch.manual_seed(seed)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        posterior = cast(
            gpytorch.distributions.MultitaskMultivariateNormal,
            fit.model(_tensor(x)),
        )
        draw = posterior.rsample().numpy()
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

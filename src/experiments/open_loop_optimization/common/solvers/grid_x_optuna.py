"""Grid-over-Optuna solver.

Enumerates a coarse Cartesian grid over the outer (adversary) team's
parameters; for each grid cell it runs an inner Optuna study that
optimises the inner (defender) team against the fixed outer parameters.
This is the "small outer space" alternative to :mod:`nested_optuna` --
trivially parallelisable and yields a full bimatrix-like view when you
want explicit NE analysis rather than an adaptive bilevel search.

Every evaluated point (outer cell x inner trial) is logged to
``cfg.artifacts_dir/trials.jsonl`` in the same shape the grid/optuna
solvers use, so post-hoc payoff analysis can treat all solvers
uniformly. Each record's ``params`` carries both the fixed outer
parameters and the sampled inner parameters; ``extra.outer_cell`` is the
grid-cell index.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import optuna

from experiments.open_loop_optimization.common.solvers._io import (
    best_objective,
    write_trials_jsonl,
)
from experiments.open_loop_optimization.common.solvers.base import (
    Evaluator,
    SolverResult,
    TeamScores,
    Trial,
)
from experiments.open_loop_optimization.common.solvers.optuna import _suggest


@dataclass
class GridXOptunaSolverConfig:
    """Hydra config for :class:`GridXOptunaSolver`.

    Attributes:
        outer_params: Mapping from a dotted parameter path of the outer
            (adversary) team to the list of values the grid sweeps.
        inner_search_space: Mapping from a dotted parameter path of the
            inner (defender) team to an Optuna distribution spec (see
            :mod:`experiments.open_loop_optimization.common.solvers.optuna`).
        outer_team: Team held fixed at each grid cell.
        inner_team: Team the inner Optuna study optimises.
        n_inner_trials: Inner Optuna trials run per outer grid cell.
        inner_direction: ``"maximize"`` or ``"minimize"`` the inner team.
        artifacts_dir: Where ``trials.jsonl`` is written.
        seed: Optional sampler seed for reproducibility.
    """

    outer_params: dict[str, list[Any]]
    inner_search_space: dict[str, dict[str, Any]]
    outer_team: str
    inner_team: str
    n_inner_trials: int
    inner_direction: str
    artifacts_dir: Path
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate the direction, trial count, and the two spaces.

        Raises:
            ValueError: If ``inner_direction`` is neither ``"maximize"``
                nor ``"minimize"``; if ``n_inner_trials`` is not a
                positive int; or if ``outer_params`` or
                ``inner_search_space`` is empty.
        """
        if self.inner_direction not in ("maximize", "minimize"):
            raise ValueError(
                f"inner_direction must be 'maximize' or 'minimize', got "
                f"{self.inner_direction!r}."
            )
        if not isinstance(self.n_inner_trials, int) or self.n_inner_trials <= 0:
            raise ValueError(
                f"n_inner_trials must be a positive int, got "
                f"{self.n_inner_trials!r}."
            )
        if not self.outer_params:
            raise ValueError(
                "outer_params must declare at least one parameter."
            )
        if not self.inner_search_space:
            raise ValueError(
                "inner_search_space must declare at least one parameter."
            )


class GridXOptunaSolver:
    """Coarse outer grid, inner Optuna study per cell."""

    name: str = "grid_x_optuna"

    def __init__(self, cfg: GridXOptunaSolverConfig) -> None:
        """Store the config; studies are constructed in :meth:`run`.

        Args:
            cfg: Outer grid, inner search space, teams, and run
                settings for this solver.
        """
        self.cfg: GridXOptunaSolverConfig = cfg

    def run(self, evaluator: Evaluator) -> SolverResult:
        """Enumerate the outer grid; per cell, optimise the inner team.

        Args:
            evaluator: Maps a merged ``{outer, inner}`` parameter dict to
                a per-team score dict; called once per inner trial.

        Returns:
            A ``SolverResult`` carrying every evaluated point (all cells'
            trials), the best inner-team objective across them, and the
            artifacts directory where ``trials.jsonl`` was written.
        """
        self.cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        # Sort keys so cell indices are stable regardless of mapping order.
        keys: list[str] = sorted(self.cfg.outer_params.keys())
        value_lists: list[list[Any]] = [self.cfg.outer_params[k] for k in keys]

        trials: list[Trial] = []
        for cell_idx, combo in enumerate(itertools.product(*value_lists)):
            outer_params: dict[str, Any] = dict(zip(keys, combo))
            trials.extend(self._run_cell(evaluator, cell_idx, outer_params))

        write_trials_jsonl(self.cfg.artifacts_dir / "trials.jsonl", trials)
        return SolverResult(
            trials=trials,
            objective_value=best_objective(
                trials, self.cfg.inner_team, self.cfg.inner_direction
            ),
            artifacts_dir=self.cfg.artifacts_dir,
        )

    def _run_cell(
        self,
        evaluator: Evaluator,
        cell_idx: int,
        outer_params: dict[str, Any],
    ) -> list[Trial]:
        """Run one inner Optuna study with ``outer_params`` held fixed.

        Args:
            evaluator: Maps a merged ``{outer, inner}`` parameter dict to
                a per-team score dict; called once per inner trial.
            cell_idx: Index of this outer grid cell, used to build stable
                trial ids and recorded as ``extra.outer_cell``.
            outer_params: The outer-team parameters held fixed for this
                cell, merged into every inner trial's params.

        Returns:
            One ``Trial`` per Optuna trial in this cell (including pruned
            ones), with the fixed outer params merged into ``params`` and
            the Optuna end state plus cell index recorded in ``extra``.

        Raises:
            optuna.TrialPruned: Raised inside the inner ``objective`` (and
                caught by Optuna) when a point yields no score for the
                inner team, so the point is logged without feeding Optuna
                a fabricated value.
        """
        study = optuna.create_study(
            direction=self.cfg.inner_direction,
            sampler=optuna.samplers.TPESampler(seed=self.cfg.seed),
        )

        def objective(trial: optuna.Trial) -> float:
            """Sample inner params, evaluate, and return the inner score.

            Args:
                trial: Optuna trial to sample the inner params from.

            Returns:
                The inner team's score for the sampled inner params.
            """
            inner_params: dict[str, Any] = {
                key: _suggest(trial, key, spec)
                for key, spec in self.cfg.inner_search_space.items()
            }
            scores: TeamScores = evaluator({**outer_params, **inner_params})
            trial.set_user_attr("scores", scores)
            trial.set_user_attr(
                "extra", dict(getattr(evaluator, "last_status", {}))
            )
            if self.cfg.inner_team not in scores:
                # Failed / no-score point: keep it (logged) but do not feed
                # Optuna a fabricated value.
                raise optuna.TrialPruned()
            return float(scores[self.cfg.inner_team])

        study.optimize(objective, n_trials=self.cfg.n_inner_trials)

        cell_trials: list[Trial] = []
        for t in study.get_trials(deepcopy=False):
            extra: dict[str, Any] = dict(t.user_attrs.get("extra", {}))
            extra["optuna_state"] = t.state.name
            extra["outer_cell"] = cell_idx
            cell_trials.append(
                Trial(
                    trial_id=f"gxo_c{cell_idx:03d}_t{t.number:04d}",
                    params={**outer_params, **dict(t.params)},
                    scores=dict(t.user_attrs.get("scores", {})),
                    extra=extra,
                )
            )
        return cell_trials

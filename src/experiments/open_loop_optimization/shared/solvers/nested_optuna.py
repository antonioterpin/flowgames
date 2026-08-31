"""Nested (bilevel) Optuna solver.

For each outer trial sampling the outer (adversary) team's parameters,
an inner Optuna study optimises the inner (defender) team against the
fixed adversary. The outer team's score from the inner best-response
trial is returned, so the outer study performs an adaptive bilevel search.

The outer study is persisted to ``cfg.artifacts_dir/outer_journal.log``
(a file-based Optuna ``JournalStorage``, matching the single-level
solver and avoiding a SQLAlchemy dependency) so the outer loop is
resumable; inner studies are in-memory (transient per outer trial).
Every inner evaluation -- the actual environment runs -- is logged to
``cfg.artifacts_dir/trials.jsonl`` in the same shape the other solvers
use; ``params`` carries both the outer and inner parameters and
``extra.outer_trial`` is the owning outer-trial number.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import goggles as gg
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from experiments.open_loop_optimization.shared.solvers._io import (
    write_trials_jsonl,
)
from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    SolverResult,
    TeamScores,
    Trial,
)
from experiments.open_loop_optimization.shared.solvers.optuna import _suggest

_OUTER_STUDY_NAME: str = "nested_optuna_outer"
logger = gg.get_logger(
    "flowgames.experiments.open_loop_optimization.nested_optuna",
    scope="flowgames.experiments.open_loop_optimization.nested_optuna",
)


@dataclass
class NestedOptunaSolverConfig:
    """Hydra config for :class:`NestedOptunaSolver`.

    Attributes:
        outer_search_space: Dotted parameter path -> distribution spec
            for the outer (adversary) team.
        inner_search_space: Dotted parameter path -> distribution spec
            for the inner (defender) team.
        outer_team: Team the outer study optimises at the inner best response.
        inner_team: Team each inner study optimises.
        n_outer_trials: Number of outer (adversary) trials.
        n_inner_trials: Inner trials run per outer trial.
        outer_direction: ``"maximize"`` or ``"minimize"`` the outer team.
        inner_direction: ``"maximize"`` or ``"minimize"`` the inner team.
        artifacts_dir: Where the outer journal and ``trials.jsonl`` go.
        seed: Optional sampler seed for reproducibility.
        outer_n_startup_trials: Outer trials sampled randomly before TPE.
        inner_n_startup_trials: Trials sampled randomly before TPE in every
            inner study.
    """

    outer_search_space: dict[str, dict[str, Any]]
    inner_search_space: dict[str, dict[str, Any]]
    outer_team: str
    inner_team: str
    n_outer_trials: int
    n_inner_trials: int
    outer_direction: str
    inner_direction: str
    artifacts_dir: Path
    seed: int | None = None
    outer_n_startup_trials: int = 10
    inner_n_startup_trials: int = 10

    def __post_init__(self) -> None:
        """Validate directions, trial counts, and the two search spaces.

        Raises:
            ValueError: If either ``outer_direction`` or ``inner_direction``
                is neither ``"maximize"`` nor ``"minimize"``, if either
                ``n_outer_trials`` or ``n_inner_trials`` is not a positive
                int, if either startup count is not a non-negative int, or if
                either search space is empty.
        """
        for direction, label in (
            (self.outer_direction, "outer_direction"),
            (self.inner_direction, "inner_direction"),
        ):
            if direction not in ("maximize", "minimize"):
                raise ValueError(
                    f"{label} must be 'maximize' or 'minimize', got "
                    f"{direction!r}."
                )
        for count, label in (
            (self.n_outer_trials, "n_outer_trials"),
            (self.n_inner_trials, "n_inner_trials"),
        ):
            if not isinstance(count, int) or count <= 0:
                raise ValueError(
                    f"{label} must be a positive int, got {count!r}."
                )
        for count, label in (
            (self.outer_n_startup_trials, "outer_n_startup_trials"),
            (self.inner_n_startup_trials, "inner_n_startup_trials"),
        ):
            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
            ):
                raise ValueError(
                    f"{label} must be a non-negative int, got {count!r}."
                )
        if not self.outer_search_space:
            raise ValueError(
                "outer_search_space must declare at least one parameter."
            )
        if not self.inner_search_space:
            raise ValueError(
                "inner_search_space must declare at least one parameter."
            )


class NestedOptunaSolver:
    """Bilevel Optuna: outer adversary study, inner defender study."""

    name: str = "nested_optuna"

    def __init__(self, cfg: NestedOptunaSolverConfig) -> None:
        """Store the config; studies are constructed in :meth:`run`.

        Args:
            cfg: Validated bilevel-solver config holding the outer/inner
                search spaces, teams, directions, trial counts, artifacts
                directory, and optional sampler seed.
        """
        self.cfg: NestedOptunaSolverConfig = cfg

    def run(self, evaluator: Evaluator) -> SolverResult:
        """Drive the bilevel study and log every inner evaluation.

        Args:
            evaluator: Callable mapping a flat ``{param: value}`` dict (the
                merged outer and inner parameters) to per-team scores; each
                call performs one real environment run.

        Returns:
            A :class:`SolverResult` holding every inner trial, the outer
            study's best value (``None`` if no outer trial completed), and
            the artifacts directory.

        Raises:
            optuna.TrialPruned: Propagated from an outer trial whose inner
                study produced no inner-team score; Optuna records the
                outer trial as pruned rather than failing the study.
        """
        if self.cfg.inner_n_startup_trials >= self.cfg.n_inner_trials:
            logger.warning(
                f"inner_n_startup_trials "
                f"({self.cfg.inner_n_startup_trials}) >= n_inner_trials "
                f"({self.cfg.n_inner_trials}): every inner NestedOptuna study "
                "will use startup/random sampling only; model-based TPE will "
                "not run."
            )

        self.cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        storage = JournalStorage(
            JournalFileBackend(
                str(self.cfg.artifacts_dir / "outer_journal.log")
            )
        )
        outer_study = optuna.create_study(
            study_name=_OUTER_STUDY_NAME,
            storage=storage,
            direction=self.cfg.outer_direction,
            sampler=optuna.samplers.TPESampler(
                seed=self.cfg.seed,
                n_startup_trials=self.cfg.outer_n_startup_trials,
            ),
            load_if_exists=True,
        )
        existing_startup_count = len(
            outer_study.get_trials(
                deepcopy=False,
                states=(
                    optuna.trial.TrialState.COMPLETE,
                    optuna.trial.TrialState.PRUNED,
                ),
            )
        )
        remaining_startup = max(
            0, self.cfg.outer_n_startup_trials - existing_startup_count
        )
        if remaining_startup >= self.cfg.n_outer_trials:
            logger.warning(
                f"outer_n_startup_trials "
                f"({self.cfg.outer_n_startup_trials}) leaves "
                f"{remaining_startup} startup trials after "
                f"{existing_startup_count} existing completed/pruned trials: "
                "the requested outer trials will use startup/random sampling "
                "only; model-based TPE will not run during this invocation."
            )

        # Every inner evaluation (a real env run) is collected here.
        trials: list[Trial] = []

        def outer_objective(outer_trial: optuna.Trial) -> float:
            """Score one outer trial at the inner team's best response.

            Args:
                outer_trial: Outer Optuna trial to sample outer params from.

            Returns:
                The outer-team score from the best inner-response trial.
            """
            outer_params: dict[str, Any] = {
                key: _suggest(outer_trial, key, spec)
                for key, spec in self.cfg.outer_search_space.items()
            }
            inner_best: float | None = self._run_inner(
                evaluator, outer_trial.number, outer_params, trials
            )
            if inner_best is None:
                # No inner trial produced an inner-team score: prune the
                # outer trial rather than feed a fabricated value.
                raise optuna.TrialPruned()
            return inner_best

        outer_study.optimize(outer_objective, n_trials=self.cfg.n_outer_trials)

        write_trials_jsonl(self.cfg.artifacts_dir / "trials.jsonl", trials)

        objective_value: float | None
        try:
            objective_value = float(outer_study.best_value)
        except ValueError:
            objective_value = None

        return SolverResult(
            trials=trials,
            objective_value=objective_value,
            artifacts_dir=self.cfg.artifacts_dir,
        )

    def _run_inner(
        self,
        evaluator: Evaluator,
        outer_number: int,
        outer_params: dict[str, Any],
        trials: list[Trial],
    ) -> float | None:
        """Optimise the inner team with ``outer_params`` fixed.

        Runs a transient in-memory inner study, appending every inner
        trial (with the merged outer/inner params and the owning outer
        trial number) to ``trials``.

        Args:
            evaluator: Callable mapping merged outer/inner params to
                per-team scores; each call is one real environment run.
            outer_number: Number of the owning outer trial, recorded on
                each inner ``Trial`` and used to build its ``trial_id``.
            outer_params: The outer team's parameters, held fixed across
                this inner study and merged into every evaluation.
            trials: Accumulator extended in place with one
                :class:`Trial` per inner trial.

        Returns:
            The outer-team score from the inner study's best-response trial,
            or ``None`` if there is no best trial or that trial has no score
            for the configured outer team.

        Raises:
            optuna.TrialPruned: Raised internally by the inner objective
                (and absorbed by Optuna) when an evaluation yields no
                score for ``inner_team``; such trials do not contribute a
                best value.
        """
        inner_study = optuna.create_study(
            direction=self.cfg.inner_direction,
            sampler=optuna.samplers.TPESampler(
                seed=self.cfg.seed,
                n_startup_trials=self.cfg.inner_n_startup_trials,
            ),
        )

        def inner_objective(inner_trial: optuna.Trial) -> float:
            """Evaluate one inner trial against the fixed adversary.

            Args:
                inner_trial: Inner Optuna trial to sample inner params from.

            Returns:
                The inner team's score against the fixed outer adversary.
            """
            inner_params: dict[str, Any] = {
                key: _suggest(inner_trial, key, spec)
                for key, spec in self.cfg.inner_search_space.items()
            }
            scores: TeamScores = evaluator({**outer_params, **inner_params})
            inner_trial.set_user_attr("scores", scores)
            inner_trial.set_user_attr(
                "extra", dict(getattr(evaluator, "last_status", {}))
            )
            if self.cfg.inner_team not in scores:
                raise optuna.TrialPruned()
            return float(scores[self.cfg.inner_team])

        inner_study.optimize(inner_objective, n_trials=self.cfg.n_inner_trials)

        for t in inner_study.get_trials(deepcopy=False):
            extra: dict[str, Any] = dict(t.user_attrs.get("extra", {}))
            extra["optuna_state"] = t.state.name
            extra["outer_trial"] = outer_number
            trials.append(
                Trial(
                    trial_id=f"no_o{outer_number:04d}_i{t.number:04d}",
                    params={**outer_params, **dict(t.params)},
                    scores=dict(t.user_attrs.get("scores", {})),
                    extra=extra,
                )
            )

        try:
            best_inner_trial = inner_study.best_trial
        except ValueError:
            return None
        scores: TeamScores = dict(best_inner_trial.user_attrs.get("scores", {}))
        if self.cfg.outer_team not in scores:
            return None
        return float(scores[self.cfg.outer_team])

"""Single-level Optuna solver.

Optimises the ``objective_team`` score over the search space declared in
``cfg.search_space`` using the Optuna Python API directly (no Hydra
sweeper). The study is persisted to ``cfg.artifacts_dir/optuna_journal.log`` (a
file-based Optuna ``JournalStorage`` — chosen over the SQLite RDB
backend so the solver does not depend on SQLAlchemy/alembic) so a run is
resumable, and every evaluated point is also written to
``cfg.artifacts_dir/trials.jsonl`` in the same shape the grid solver
writes, so post-hoc payoff analysis can treat both solvers uniformly.

``search_space`` maps a dotted parameter path (e.g.
``teams.motor.sine.freq_hz``) to a distribution spec::

    {type: float,       low: 0.0, high: 10.0, [step: ..., log: true]}
    {type: int,         low: 1,   high: 6,    [step: 1, log: false]}
    {type: categorical, choices: [a, b, c]}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from experiments.common.open_loop_optimization.solvers._io import (
    write_trials_jsonl,
)
from experiments.common.open_loop_optimization.solvers.base import (
    Evaluator,
    SolverResult,
    TeamScores,
    Trial,
)

# Stable study name; resumability comes from the per-run artifacts_dir
# (each run gets its own timestamped dir, hence its own optuna.db).
_STUDY_NAME: str = "open_loop_optimization"


@dataclass
class OptunaSolverConfig:
    """Hydra config for :class:`OptunaSolver`.

    Attributes:
        search_space: Mapping from dotted parameter path to a
            distribution spec (see module docstring).
        objective_team: Team whose score Optuna optimises. Other teams
            are still logged per trial.
        n_trials: Number of (new) trials to run this invocation.
        direction: ``"maximize"`` or ``"minimize"`` the objective.
        artifacts_dir: Where the JSONL log and ``optuna.db`` are written.
        seed: Optional sampler seed for reproducibility.
    """

    search_space: dict[str, dict[str, Any]]
    objective_team: str
    n_trials: int
    direction: str
    artifacts_dir: Path
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate direction, trial count, and the search space.

        Raises:
            ValueError: If ``direction`` is neither ``"maximize"`` nor
                ``"minimize"``, if ``n_trials`` is not a positive int, or
                if ``search_space`` is empty.
        """
        if self.direction not in ("maximize", "minimize"):
            raise ValueError(
                f"direction must be 'maximize' or 'minimize', got "
                f"{self.direction!r}."
            )
        if not isinstance(self.n_trials, int) or self.n_trials <= 0:
            raise ValueError(
                f"n_trials must be a positive int, got {self.n_trials!r}."
            )
        if not self.search_space:
            raise ValueError(
                "search_space must declare at least one parameter."
            )


def _suggest(trial: optuna.Trial, name: str, spec: dict[str, Any]) -> Any:
    """Sample one parameter from its distribution spec.

    Args:
        trial: The active Optuna trial that records the suggested value.
        name: Dotted parameter path used as the Optuna parameter name.
        spec: Distribution spec for this parameter. ``type`` selects the
            distribution (``"float"``, ``"int"``, or ``"categorical"``);
            ``low``/``high`` (with optional ``step`` and ``log``) bound the
            numeric ranges, and ``choices`` lists the categorical options.

    Returns:
        The sampled value, whose type matches the spec's ``type``.

    Raises:
        ValueError: If ``spec["type"]`` is not one of ``"float"``,
            ``"int"``, or ``"categorical"``.
    """
    kind: str = str(spec.get("type", "float"))
    if kind == "float":
        return trial.suggest_float(
            name,
            float(spec["low"]),
            float(spec["high"]),
            step=spec.get("step"),
            log=bool(spec.get("log", False)),
        )
    if kind == "int":
        return trial.suggest_int(
            name,
            int(spec["low"]),
            int(spec["high"]),
            step=int(spec.get("step", 1)),
            log=bool(spec.get("log", False)),
        )
    if kind == "categorical":
        return trial.suggest_categorical(name, list(spec["choices"]))
    raise ValueError(
        f"search_space['{name}'].type must be one of "
        f"'float', 'int', 'categorical', got {kind!r}."
    )


class OptunaSolver:
    """Single-level Optuna optimisation over ``cfg.search_space``."""

    name: str = "optuna"

    def __init__(self, cfg: OptunaSolverConfig) -> None:
        """Store the config; study construction is deferred to :meth:`run`.

        Args:
            cfg: Validated solver config describing the search space,
                objective team, trial budget, direction, artifacts dir,
                and optional sampler seed.
        """
        self.cfg: OptunaSolverConfig = cfg

    def run(self, evaluator: Evaluator) -> SolverResult:
        """Drive the Optuna study and log every evaluated point.

        Creates (or resumes) the journal-backed study, runs
        ``cfg.n_trials`` new trials, mirrors every evaluated point to
        ``trials.jsonl``, and reports the best objective value.

        Args:
            evaluator: Callable mapping a params dict to a
                ``dict[team, score]``. An optional ``last_status``
                attribute, when present, is recorded as per-trial extras.

        Returns:
            A :class:`SolverResult` holding every collected trial, the
            best objective value (``None`` if no trial scored the
            objective team), and the artifacts dir.

        Raises:
            ValueError: If a search-space spec has an unsupported ``type``
                (propagated from :func:`_suggest`).
        """
        self.cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        log_path: Path = self.cfg.artifacts_dir / "trials.jsonl"
        # File-based journal storage: resumable without SQLAlchemy/alembic.
        storage = JournalStorage(
            JournalFileBackend(
                str(self.cfg.artifacts_dir / "optuna_journal.log")
            )
        )

        study = optuna.create_study(
            study_name=_STUDY_NAME,
            storage=storage,
            direction=self.cfg.direction,
            sampler=optuna.samplers.TPESampler(seed=self.cfg.seed),
            load_if_exists=True,
        )

        objective_team: str = self.cfg.objective_team

        def objective(trial: optuna.Trial) -> float:
            """Evaluate one trial and return the objective team's score.

            Args:
                trial: Optuna trial to sample the search-space params from.

            Returns:
                The objective team's score for the sampled params.
            """
            params: dict[str, Any] = {
                key: _suggest(trial, key, spec)
                for key, spec in self.cfg.search_space.items()
            }
            scores: TeamScores = evaluator(params)
            # Mirror the grid solver: record how the trial ended so a bad
            # point is distinguishable from a crashed / hung trial.
            extra: dict[str, Any] = dict(getattr(evaluator, "last_status", {}))
            trial.set_user_attr("scores", scores)
            trial.set_user_attr("extra", extra)
            if objective_team not in scores:
                # Failed / no-score trial: keep it in the study (and the
                # JSONL log) but do not feed Optuna a fabricated value.
                raise optuna.TrialPruned()
            return float(scores[objective_team])

        study.optimize(objective, n_trials=self.cfg.n_trials)

        trials: list[Trial] = self._collect_trials(study)
        write_trials_jsonl(log_path, trials)

        objective_value: float | None
        try:
            objective_value = float(study.best_value)
        except ValueError:
            # No trial completed with a value for the objective team.
            objective_value = None

        return SolverResult(
            trials=trials,
            objective_value=objective_value,
            artifacts_dir=self.cfg.artifacts_dir,
        )

    @staticmethod
    def _collect_trials(study: optuna.Study) -> list[Trial]:
        """Build ``Trial`` records from the study (incl. resumed trials).

        Args:
            study: The Optuna study to read trials from, including any
                trials carried over from a resumed run.

        Returns:
            One :class:`Trial` per study trial, carrying the trial id,
            sampled params, recorded scores, and extras (with the Optuna
            terminal state added under ``optuna_state``).
        """
        trials: list[Trial] = []
        for t in study.get_trials(deepcopy=False):
            extra: dict[str, Any] = dict(t.user_attrs.get("extra", {}))
            extra["optuna_state"] = t.state.name
            trials.append(
                Trial(
                    trial_id=f"optuna_{t.number:04d}",
                    params=dict(t.params),
                    scores=dict(t.user_attrs.get("scores", {})),
                    extra=extra,
                )
            )
        return trials

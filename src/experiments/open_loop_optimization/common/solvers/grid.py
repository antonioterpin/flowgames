"""Grid-sweep solver.

Enumerates the full Cartesian product of the per-parameter value lists
in ``cfg.params`` and calls the evaluator on every point. Writes a JSONL
log of every trial into ``cfg.artifacts_dir`` so post-hoc NE / bimatrix
analysis has the full payoff structure available.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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

Direction = Literal["maximize", "minimize"]


@dataclass
class GridSolverConfig:
    """Hydra config for :class:`GridSolver`.

    Attributes:
        params: Mapping from parameter name to the list of values the
            grid should sweep over.
        objective_team: Team whose average score is returned as the
            solver's scalar objective. Other teams are still logged.
        artifacts_dir: Where to write the JSONL trial log.
        direction: Whether the best objective is the max or the min of
            the per-trial team scores. Matches the other solver configs
            so a reward whose semantics are "minimize" is not silently
            reported inverted.
    """

    params: dict[str, list[Any]]
    objective_team: str
    artifacts_dir: Path
    direction: Direction = "maximize"

    def __post_init__(self) -> None:
        """Validate the optimisation direction.

        Raises:
            ValueError: If ``direction`` is neither ``"maximize"`` nor
                ``"minimize"``.
        """
        if self.direction not in ("maximize", "minimize"):
            raise ValueError(
                f"direction must be 'maximize' or 'minimize', got "
                f"{self.direction!r}."
            )


class GridSolver:
    """Dense Cartesian-product sweep over ``cfg.params``."""

    name: str = "grid"

    def __init__(self, cfg: GridSolverConfig) -> None:
        """Store the config; the sweep itself runs in :meth:`run`.

        Args:
            cfg: Grid-sweep settings: the per-parameter value lists to
                enumerate, the team whose average score is the scalar
                objective, the optimisation direction, and where to write
                the trial log.
        """
        self.cfg: GridSolverConfig = cfg

    def run(self, evaluator: Evaluator) -> SolverResult:
        """Enumerate the grid and evaluate every point.

        Args:
            evaluator: Callable mapping a single parameter assignment to
                its per-team scores. Its optional ``last_status`` attribute,
                if present, is recorded on each trial so an ok point is
                distinguishable from a crashed or hung one.

        Returns:
            The full set of trials, the best objective value for
            ``cfg.objective_team`` under ``cfg.direction`` (``None`` if no
            trial scored that team), and the artifacts directory holding the
            JSONL trial log.
        """
        self.cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        log_path: Path = self.cfg.artifacts_dir / "trials.jsonl"

        # Sort keys so trial ids map to the same grid point regardless of
        # cfg.params insertion order (Hydra CLI overrides can reorder the
        # mapping; without this an interrupted-then-resumed run would map
        # the same id to a different point).
        keys: list[str] = sorted(self.cfg.params.keys())
        value_lists: list[list[Any]] = [self.cfg.params[k] for k in keys]
        trials: list[Trial] = []

        for i, combo in enumerate(itertools.product(*value_lists)):
            params: dict[str, Any] = dict(zip(keys, combo))
            scores: TeamScores = evaluator(params)
            # The evaluator records how the trial ended (ok /
            # subprocess_failed / timeout / no_scores) so a bad
            # point is distinguishable from a crashed/hung trial.
            extra: dict[str, Any] = dict(getattr(evaluator, "last_status", {}))
            trials.append(
                Trial(
                    trial_id=f"grid_{i:04d}",
                    params=params,
                    scores=scores,
                    extra=extra,
                )
            )

        write_trials_jsonl(log_path, trials)

        objective_value: float | None = best_objective(
            trials, self.cfg.objective_team, self.cfg.direction
        )
        return SolverResult(
            trials=trials,
            objective_value=objective_value,
            artifacts_dir=self.cfg.artifacts_dir,
        )

"""Solver protocol for open_loop_optimization.

A :class:`Solver` orchestrates the *search* over a parameter space; it
does not know how to run an experiment. Evaluating a point is delegated
to an :data:`Evaluator`, which returns a ``dict[team, score]`` so every
solver stays compatible with multi-team (adversarial, NE) analyses even
when only one team is present.

All concrete solvers live in sibling modules and are registered in
``solvers/__init__.py``.

Type aliases and data classes (:data:`Params`, :data:`TeamScores`,
:data:`Evaluator`, :class:`Trial`, :class:`SolverResult`) are defined
in :mod:`experiments.open_loop_optimization.common.solver_types`.
"""

from __future__ import annotations

from typing import Protocol

from experiments.open_loop_optimization.common.solver_types import (
    Evaluator,
    Params,
    SolverResult,
    TeamScores,
    Trial,
)

__all__ = [
    "Evaluator",
    "Params",
    "Solver",
    "SolverResult",
    "TeamScores",
    "Trial",
]


class Solver(Protocol):
    """Search-space orchestrator."""

    name: str

    def run(self, evaluator: Evaluator) -> SolverResult:
        """Drive ``evaluator`` over the search space and collect trials.

        Args:
            evaluator: Callable that runs one experiment for a candidate
                parameter point and returns its per-team scores. The solver
                chooses the points; the evaluator owns how a point is run.

        Returns:
            A :class:`SolverResult` holding every evaluated trial, the best
            objective value found (or ``None`` if undefined), and the
            directory of any artifacts produced.
        """
        ...

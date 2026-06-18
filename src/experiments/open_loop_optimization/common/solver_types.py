"""Shared type aliases and data classes for open_loop_optimization solvers.

Solvers orchestrate the search over a parameter space; evaluating one
point is delegated to an :data:`Evaluator`, which returns a
``dict[team, score]`` so every solver stays compatible with multi-team
(adversarial, NE) analyses even when only one team is present.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

Params: TypeAlias = dict[str, Any]
TeamScores: TypeAlias = dict[str, float]
Evaluator: TypeAlias = Callable[[Params], TeamScores]


@dataclass
class Trial:
    """One evaluated point in the search space."""

    trial_id: str
    params: Params
    scores: TeamScores
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverResult:
    """Outcome of a full solver run."""

    trials: list[Trial]
    objective_value: float | None
    artifacts_dir: Path

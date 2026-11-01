"""Solver registry for open_loop_optimization.

Solvers orchestrate the search over a parameter space and delegate each
point evaluation to an :data:`Evaluator`. Adding a new solver means
dropping a module here and registering it in :data:`SOLVERS`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    Solver,
    SolverResult,
    Trial,
)
from experiments.open_loop_optimization.shared.solvers.grid import (
    GridSolver,
    GridSolverConfig,
)
from experiments.open_loop_optimization.shared.solvers.grid_x_optuna import (
    GridXOptunaSolver,
    GridXOptunaSolverConfig,
)
from experiments.open_loop_optimization.shared.solvers.nested_optuna import (
    NestedOptunaSolver,
    NestedOptunaSolverConfig,
)
from experiments.open_loop_optimization.shared.solvers.optuna import (
    OptunaSolver,
    OptunaSolverConfig,
)


def _beacon_config(**kwargs: Any) -> Any:
    """Load the BEACON configuration when the solver is selected."""
    from .beacon import BeaconSolverConfig  # noqa: PLC0415 - lazy JAX import

    return BeaconSolverConfig(**kwargs)


def _beacon_solver(cfg: Any, **kwargs: Any) -> Solver:
    """Construct BEACON without loading JAX for other solver selections."""
    from .beacon import BeaconSolver  # noqa: PLC0415 - lazy JAX import

    return BeaconSolver(cfg, **kwargs)


SOLVERS: dict[str, Callable[..., Solver]] = {
    GridSolver.name: GridSolver,
    OptunaSolver.name: OptunaSolver,
    NestedOptunaSolver.name: NestedOptunaSolver,
    GridXOptunaSolver.name: GridXOptunaSolver,
    "beacon": _beacon_solver,
}

SOLVER_CONFIGS: dict[str, Callable[..., Any]] = {
    GridSolver.name: GridSolverConfig,
    OptunaSolver.name: OptunaSolverConfig,
    NestedOptunaSolver.name: NestedOptunaSolverConfig,
    GridXOptunaSolver.name: GridXOptunaSolverConfig,
    "beacon": _beacon_config,
}

# Solvers whose ``run()`` is actually implemented. The set is kept as
# an explicit gate so a future scaffold can be registered
# (for Hydra config-group composition) without being dispatchable
# until its ``run()`` is done.
IMPLEMENTED_SOLVERS: frozenset[str] = frozenset(
    {
        GridSolver.name,
        OptunaSolver.name,
        GridXOptunaSolver.name,
        NestedOptunaSolver.name,
        "beacon",
    }
)

__all__ = [
    "IMPLEMENTED_SOLVERS",
    "SOLVERS",
    "SOLVER_CONFIGS",
    "Evaluator",
    "Solver",
    "SolverResult",
    "Trial",
]

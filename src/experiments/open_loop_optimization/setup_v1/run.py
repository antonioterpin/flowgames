r"""Hydra entry point for open_loop_optimization (setup_v1).

Thin dispatcher: composes a Hydra config, picks a solver from
``cfg.solver.name``, builds an :data:`Evaluator` that shells out to
``run_one`` in an isolated subprocess, and hands both to the solver.
Solvers are registered in :mod:`experiments.open_loop_optimization.common.
solvers`.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import hydra
from omegaconf import DictConfig, OmegaConf

from experiments.open_loop_optimization.common.solvers import (
    IMPLEMENTED_SOLVERS,
    SOLVER_CONFIGS,
    SOLVERS,
)
from experiments.open_loop_optimization.common.solvers.base import (
    Evaluator,
    Solver,
    SolverResult,
)
from experiments.open_loop_optimization.setup_v1.evaluator import (
    artifacts_dir_for,
    make_evaluator,
)

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> float | None:
    """Dispatch to the configured solver.

    Args:
        cfg: Hydra-composed config; ``cfg.solver.name`` selects the
            solver and ``cfg.solver`` supplies its constructor kwargs.

    Returns:
        The solver's objective value, or ``None`` if it has none.

    Raises:
        ValueError: If the solver name is unknown or registered but not
            yet implemented.
    """
    run_timestamp: str = datetime.now().strftime("%Y%m%d_%H%M%S")

    solver_name = cfg.solver.name
    if solver_name not in SOLVERS:
        raise ValueError(
            f"Unknown solver '{solver_name}'. Registered: {list(SOLVERS)}"
        )
    if solver_name not in IMPLEMENTED_SOLVERS:
        raise ValueError(
            f"Solver '{solver_name}' is registered but not yet implemented "
            f"(scaffold). Implemented solvers: {sorted(IMPLEMENTED_SOLVERS)}."
        )

    artifacts_dir: Path = artifacts_dir_for(base_cfg=cfg)

    solver_cfg_dict: dict[str, Any] = cast(
        "dict[str, Any]",
        OmegaConf.to_container(cfg=cfg.solver, resolve=True),
    )
    solver_cfg_dict.pop("name", None)
    solver_cfg_dict["artifacts_dir"] = artifacts_dir
    solver_cfg = SOLVER_CONFIGS[solver_name](**solver_cfg_dict)
    solver: Solver = SOLVERS[solver_name](solver_cfg)

    evaluator: Evaluator = make_evaluator(
        base_cfg=cfg,
        run_timestamp=run_timestamp,
        solver_name=solver_name,
    )

    print(
        f"\n[run] solver={solver_name} "
        f"artifacts_dir={artifacts_dir} "
        f"timestamp={run_timestamp}"
    )
    result: SolverResult = solver.run(evaluator)
    print(
        f"[run] solver done: {len(result.trials)} trials | "
        f"objective_value={result.objective_value}"
    )
    return result.objective_value


if __name__ == "__main__":
    main()

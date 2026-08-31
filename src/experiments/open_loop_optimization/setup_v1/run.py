r"""Hydra entry point for open_loop_optimization (setup_v1).

Thin dispatcher: composes a Hydra config, picks a solver from
``cfg.solver.name``, builds an :data:`Evaluator` that shells out to
``run_one`` in an isolated subprocess, and hands both to the solver.
Solvers are registered in :mod:`experiments.open_loop_optimization.shared.
solvers`.
"""

from __future__ import annotations

import os

import hydra
from omegaconf import DictConfig

from experiments.open_loop_optimization.setup_v1.evaluator import (
    artifacts_dir_for,
    make_evaluator,
)
from experiments.open_loop_optimization.shared.runner import run_solver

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
    return run_solver(
        cfg,
        artifacts_dir_for=artifacts_dir_for,
        make_evaluator=make_evaluator,
    )


if __name__ == "__main__":
    main()

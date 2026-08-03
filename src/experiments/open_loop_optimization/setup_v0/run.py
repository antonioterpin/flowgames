r"""Hydra entry point for open_loop_optimization (setup_v0).

Thin dispatcher: composes a Hydra config, picks a solver from
``cfg.solver.name``, builds an :data:`Evaluator` that shells out to
``run_one`` in an isolated subprocess, and hands both to the solver.
Solvers are registered in :mod:`experiments.open_loop_optimization.common.
solvers`.
"""

from __future__ import annotations

import os

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from omegaconf import DictConfig

from experiments.open_loop_optimization.common.runner import run_solver
from experiments.open_loop_optimization.setup_v0.evaluator import (
    artifacts_dir_for,
    make_evaluator,
)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> float | None:
    """Dispatch to the configured solver.

    Args:
        cfg: Hydra-composed config; ``cfg.solver.name`` selects the
            solver and ``cfg.solver`` holds its parameters.

    Returns:
        The solver's objective value, or ``None`` if it reports none.

    Raises:
        ValueError: If ``cfg.solver.name`` is unknown or registered but
            not yet implemented.
    """
    return run_solver(
        cfg,
        artifacts_dir_for=artifacts_dir_for,
        make_evaluator=make_evaluator,
    )


if __name__ == "__main__":
    main()

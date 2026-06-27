"""Evaluator factory for the open_loop_optimization solver (setup_v1).

Thin wrapper around
:mod:`experiments.open_loop_optimization.common.evaluator` that
points the trial subprocess at the setup_v1 ``run_one`` module and
forwards the solver name so W&B dashboards can filter by solver.
"""

from __future__ import annotations

from omegaconf.dictconfig import DictConfig

from experiments.open_loop_optimization.common.evaluator import (
    artifacts_dir_for,
)
from experiments.open_loop_optimization.common.evaluator import (
    make_evaluator as _make_evaluator_common,
)
from experiments.open_loop_optimization.common.solver_types import Evaluator

_RUN_ONE_MODULE: str = "experiments.open_loop_optimization.setup_v1.run_one"

__all__ = ["Evaluator", "artifacts_dir_for", "make_evaluator"]


def make_evaluator(
    *,
    base_cfg: DictConfig,
    run_timestamp: str,
    solver_name: str,
) -> Evaluator:
    """Build an :data:`Evaluator` that shells out to v1's ``run_one``.

    Args:
        base_cfg: Hydra-composed config for the experiment; each trial
            is a deep copy with the solver's dotted-path params applied.
        run_timestamp: Shared timestamp for all trials in this solver
            invocation; used to group W&B runs.
        solver_name: Solver name logged on every trial so W&B
            dashboards can filter by solver.

    Returns:
        An :data:`Evaluator` that scores one parameter point per call.
    """
    return _make_evaluator_common(
        base_cfg=base_cfg,
        run_timestamp=run_timestamp,
        run_one_module=_RUN_ONE_MODULE,
        solver_name=solver_name,
    )

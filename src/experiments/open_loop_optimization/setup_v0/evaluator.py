"""Evaluator factory for the open_loop_optimization solver (setup_v0).

Thin wrapper around
:mod:`experiments.open_loop_optimization.shared.evaluator` that
points the trial subprocess at the setup_v0 ``run_one`` module.
"""

from __future__ import annotations

from omegaconf import DictConfig

from experiments.open_loop_optimization.setup_v0.configs.agents import (
    ENV_AGENT_RPC_PORT_ENV,
)
from experiments.open_loop_optimization.setup_v0.configs.network import (
    MOTOR_PORT_ENV,
    PROP_PORT_ENV,
)
from experiments.open_loop_optimization.shared.evaluator import (
    artifacts_dir_for,
)
from experiments.open_loop_optimization.shared.evaluator import (
    make_evaluator as _make_subprocess_evaluator,
)
from experiments.open_loop_optimization.shared.solver_types import Evaluator

_RUN_ONE_MODULE = "experiments.open_loop_optimization.setup_v0.run_one"

# Ports v0 binds that the shared evaluator does not freshen by default: the
# agent RPC server and the two serial actuator nodes. Each must get a fresh
# free port per trial or back-to-back trials collide (TIME_WAIT on a fixed
# port -> "Address already in use", which fails the trial and the objective).
_EXTRA_PORT_ENV_VARS: tuple[str, ...] = (
    ENV_AGENT_RPC_PORT_ENV,
    PROP_PORT_ENV,
    MOTOR_PORT_ENV,
)

__all__ = ["Evaluator", "artifacts_dir_for", "make_evaluator"]


def make_evaluator(
    *,
    base_cfg: DictConfig,
    run_timestamp: str,
    solver_name: str,
) -> Evaluator:
    """Build an :data:`Evaluator` that shells out to v0's ``run_one``.

    Args:
        base_cfg: Hydra-composed config for the experiment; each trial
            deep-copies it and applies the solver's dotted-path params.
        run_timestamp: Shared timestamp for all trials in this solver
            invocation; ``run_one`` uses it to group W&B runs.
        solver_name: Name of the active solver, logged on every trial so
            W&B dashboards can filter by solver.

    Returns:
        An :data:`Evaluator` callable that scores one parameter point by
        spawning v0's ``run_one`` as an isolated subprocess.
    """
    return _make_subprocess_evaluator(
        base_cfg=base_cfg,
        run_timestamp=run_timestamp,
        run_one_module=_RUN_ONE_MODULE,
        solver_name=solver_name,
        extra_port_env_vars=_EXTRA_PORT_ENV_VARS,
    )

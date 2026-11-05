"""Shared solver dispatch for open-loop optimization entry points."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, cast

import goggles as gg
from omegaconf import DictConfig, OmegaConf

from experiments.open_loop_optimization.shared.report import summarize_result
from experiments.open_loop_optimization.shared.solvers import (
    IMPLEMENTED_SOLVERS,
    SOLVER_CONFIGS,
    SOLVERS,
)
from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    Solver,
    SolverResult,
)
from flowgames.logging import attach_console
from flowgames.pids import track_current_process

progress = gg.get_logger(__name__, scope="flowgames.experiments")


class ArtifactsDirFactory(Protocol):
    """Resolve the artifact directory for a composed setup configuration."""

    def __call__(self, *, base_cfg: DictConfig) -> Path:
        """Return the directory used by the selected solver."""
        ...


class EvaluatorFactory(Protocol):
    """Build the evaluator owned by one physical setup."""

    def __call__(
        self,
        *,
        base_cfg: DictConfig,
        run_timestamp: str,
        solver_name: str,
    ) -> Evaluator:
        """Return an evaluator for this solver invocation."""
        ...


def run_solver(
    cfg: DictConfig,
    *,
    artifacts_dir_for: ArtifactsDirFactory,
    make_evaluator: EvaluatorFactory,
) -> float | None:
    """Construct and execute the solver selected by a composed Hydra config.

    Args:
        cfg: Hydra-composed setup configuration.
        artifacts_dir_for: Setup-owned artifact-directory resolver.
        make_evaluator: Setup-owned evaluator factory.

    Returns:
        The solver's best objective value, or ``None`` if it reports none.

    Raises:
        ValueError: If the selected solver is unknown or not implemented.
    """
    attach_console()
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

    # Register the dispatcher for post-crash recovery; each trial's
    # process group gets its own record from the evaluator.
    track_current_process(f"olo_dispatcher:{solver_name}")

    artifacts_dir: Path = artifacts_dir_for(base_cfg=cfg)

    solver_cfg_dict: dict[str, Any] = cast(
        "dict[str, Any]",
        OmegaConf.to_container(cfg=cfg.solver, resolve=True),
    )
    # The summary reads the objective fields from the untouched block; the
    # copy below is mutated into constructor arguments.
    report_cfg: dict[str, Any] = dict(solver_cfg_dict)
    solver_cfg_dict.pop("name", None)
    solver_cfg_dict["artifacts_dir"] = artifacts_dir
    solver_cfg = SOLVER_CONFIGS[solver_name](**solver_cfg_dict)
    solver: Solver = SOLVERS[solver_name](solver_cfg)

    evaluator: Evaluator = make_evaluator(
        base_cfg=cfg,
        run_timestamp=run_timestamp,
        solver_name=solver_name,
    )

    progress.info(
        f"\n[run] solver={solver_name} "
        f"artifacts_dir={artifacts_dir} "
        f"timestamp={run_timestamp}"
    )
    scope = "flowgames.experiments.open_loop_optimization"
    handler_name = f"open_loop_optimization:{artifacts_dir.resolve()}"
    gg.attach(
        gg.LocalStorageHandler(artifacts_dir, name=handler_name), scopes=[scope]
    )
    try:
        result: SolverResult = solver.run(evaluator)
        progress.info(
            summarize_result(
                result, solver_name=solver_name, solver_cfg=report_cfg
            )
        )
        return result.objective_value
    finally:
        gg.detach(handler_name, scope)


__all__ = ["run_solver"]

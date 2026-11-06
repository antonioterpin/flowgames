"""Search bounded wing poses using settled episode rewards."""

import signal
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from experiments.multielementwing_control.setup_v1.controls import trial_action
from experiments.open_loop_optimization.shared.boundary_report import (
    log_boundary_report,
)
from experiments.open_loop_optimization.shared.episode import (
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.pose_evaluator import (
    force_pose_evaluator,
)
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
    BeaconSolverConfig,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env


def build_search_settings(config: dict[str, Any]) -> BeaconSolverConfig:
    """Validate the search budget and model settings before startup."""
    names = config["action_names"]
    objective = config["objective"]
    return BeaconSolverConfig(
        params={name: {"low": -1.0, "high": 1.0} for name in names},
        outputs=(
            ["mean_reward"]
            if objective == "mean_reward"
            else ["lift_mn", "drag_mn"]
        ),
        artifacts_dir=Path(config["artifacts_dir"]),
        **config["beacon"],
    )


def launch_beacon_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Explore selected forces or maximize the environment's episode reward."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    names = config["action_names"]
    objective = config["objective"]
    settings = build_search_settings(config)
    solver = BeaconSolver(
        settings,
        objective=(
            (lambda rows: np.asarray(rows).reshape(-1)) if objective else None
        ),
        objective_name=objective or "objective",
    )
    wrapper = config["env_wrapper_config"]
    (action_topic,) = wrapper["action_descriptions"]
    env = make_env(wrapper, agents_config, network_config)
    try:

        def read_forces(
            observation: dict[str, Any],
        ) -> tuple[float, float] | None:
            lift, drag, accepted = observation[config["forces_topic"]]
            if accepted != 1:
                raise IncompleteEpisodeError(
                    "Firmware refused or blocked the candidate pose"
                )
            return (
                (float(lift), float(drag))
                if np.isfinite([lift, drag]).all()
                else None
            )

        evaluator = force_pose_evaluator(
            env,
            action_topic=action_topic,
            actuator_node=config["actuator_node"],
            action_from_params=lambda params: trial_action(params, names),
            read_forces=read_forces,
            min_drag=config["min_drag"],
        )
        try:
            solver.run(evaluator)
        except (IncompleteEpisodeError, FlowGamesRunDoneError) as error:
            gg.get_logger(__name__, scope="flowgames.experiments").warning(
                f"Search stopped after {len(solver.trials)} completed trials: "
                f"{error}"
            )
            return
        if objective is None and len(solver.trials) >= 3:
            try:
                log_boundary_report(
                    trials=solver.trials, outputs=["lift_mn", "drag_mn"]
                )
            except ValueError as error:
                gg.get_logger(__name__, scope="flowgames.experiments").warning(
                    f"Boundary report unavailable: {error}"
                )
    finally:
        try:
            env.finish_run()
        finally:
            env.close()

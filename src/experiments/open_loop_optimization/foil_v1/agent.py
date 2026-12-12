"""BEACON agent for foil control, with one fixed pose per episode.

The standard environment runs on simulation or hardware. BEACON proposes
normalized controls; reset reaches and settles at each pose before measurement.
It proposes only controls the foil's soft wall leaves alone.
Completed trials are logged before selecting the next proposal.
"""

from __future__ import annotations

import signal
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import goggles as gg
from tinyros import TinyNetworkConfig

from experiments.open_loop_optimization.foil_v1 import config as foil_config
from experiments.open_loop_optimization.foil_v1 import ldmax
from experiments.open_loop_optimization.shared.boundary_report import (
    log_boundary_report,
)
from experiments.open_loop_optimization.shared.episode import (
    EpisodeEvaluator,
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.pose_evaluator import (
    force_pose_evaluator,
)
from experiments.open_loop_optimization.shared.solvers import SOLVERS
from experiments.open_loop_optimization.shared.solvers.base import (
    Trial,
)
from experiments.shared.force_metrics import DRAG_FLOOR_MN
from flowgames.actuation.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

if TYPE_CHECKING:
    from experiments.open_loop_optimization.shared.solvers.beacon import (
        BeaconSolver,
    )

logger = gg.get_logger(
    "flowgames.experiments.open_loop_optimization.beacon",
    scope="flowgames.experiments.open_loop_optimization",
)

__all__ = ["launch_beacon_agent", "pose_evaluator"]


def pose_evaluator(
    env: Any,
    *,
    action_topic: str,
    actuator_node: str,
    forces_topic: str,
) -> EpisodeEvaluator:
    """Adapt foil commands and force observations to an episode evaluator.

    Args:
        env: The standard experiment environment.
        action_topic: Topic accepting normalized controls.
        actuator_node: Component receiving candidate reset commands.
        forces_topic: Observation topic carrying lift and drag in mN.

    Returns:
        An evaluator holding one pose per episode and returning mean forces
        and their standard deviations.
    """
    evaluate = force_pose_evaluator(
        env,
        action_topic=action_topic,
        actuator_node=actuator_node,
        action_from_params=foil_config.trial_action,
        read_forces=lambda observation: (
            float(observation[forces_topic][0]),
            float(observation[forces_topic][1]),
        ),
        min_drag=DRAG_FLOOR_MN,
    )
    summarize = evaluate.summarize
    assert summarize is not None, "The force evaluator provides statistics"
    # Preserve the foil trial schema consumed by earlier reports.
    evaluate.summarize = lambda samples: {
        key: value
        for key, value in summarize(samples).items()
        if key in ("lift_mn", "drag_mn", "lift_std_mn", "drag_std_mn")
    }
    return evaluate


def launch_beacon_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run a BEACON search as the foil experiment agent.

    BEACON measures only the poses the foil holds as commanded, judged by
    the foil node's own settings: its soft wall would move any other pose,
    and the forces measured there would belong to that other pose.

    Args:
        config: BEACON's agent config: ``env_wrapper_config``,
            ``forces_topic``, ``artifacts_dir``, ``beacon`` solver settings
            and ``foil``, the foil node's actuator settings.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    artifacts_dir = Path(config["artifacts_dir"])
    objective = config.get("objective")
    if objective is not None and objective not in foil_config.OBJECTIVES:
        raise ValueError(f"Unknown foil objective: {objective!r}")
    settings = foil_config.beacon_config(
        artifacts_dir,
        outputs=(
            ("mean_reward",)
            if objective == "mean_reward"
            else foil_config.OUTPUTS
        ),
        **config["beacon"],
    )
    foil = ActuatorConfigKstx06Plus.from_config(config["foil"])
    solver = cast(
        "BeaconSolver",
        SOLVERS["beacon"](
            settings,
            admissible=foil_config.admissible(foil),
            objective=(
                None if objective is None else foil_config.OBJECTIVES[objective]
            ),
            objective_name=objective or "objective",
        ),
    )

    env = make_env(env_wrapper_config, agents_config, network_config)
    try:
        evaluator = pose_evaluator(
            env,
            action_topic=action_topic,
            actuator_node=config["actuator_node"],
            forces_topic=config["forces_topic"],
        )
        try:
            solver.run(evaluator)
        except (IncompleteEpisodeError, FlowGamesRunDoneError):
            logger.warning(
                "Run ended before the search completed. "
                "Completed evaluations have been saved."
            )
        if objective is None:
            _report(solver.trials)
        elif objective == ldmax.OBJECTIVE:
            ldmax.log_report(solver.trials)
            logger.info(ldmax.describe(solver.trials, artifacts_dir))
    finally:
        try:
            env.finish_run()
        finally:
            env.close()


def _report(trials: Sequence[Trial]) -> None:
    """Write a boundary report when enough valid measurements are available.

    Args:
        trials: Completed measurements from the current search.
    """
    try:
        log_boundary_report(
            trials=trials,
            outputs=list(foil_config.OUTPUTS),
        )
    except ValueError as error:
        logger.warning(
            f"Boundary report unavailable for {len(trials)} trials: {error}"
        )

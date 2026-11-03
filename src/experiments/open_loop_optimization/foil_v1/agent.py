"""BEACON agent for foil control, with one fixed pose per episode.

The standard environment runs on simulation or hardware. BEACON proposes
joint angles; the reset reaches and settles at each pose before its episode.
Completed trials are logged before the next proposal is selected.
"""

from __future__ import annotations

import signal
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from experiments.open_loop_optimization.foil_v1 import config as foil_config
from experiments.open_loop_optimization.foil_v1 import ldmax
from experiments.open_loop_optimization.shared.boundary_report import (
    log_boundary_report,
)
from experiments.open_loop_optimization.shared.episode import (
    EpisodeEvaluator,
    EpisodeSample,
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.solvers import SOLVERS
from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
    Trial,
)
from flowgames.actuation.hw.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.shared.kstx06plus import tip_within_limit
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap
from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesCmd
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
    max_angle_deg: Sequence[float] | np.ndarray | None = None,
    action_mapping: str = "independent",
    wall_limit_mm: float | None = None,
) -> EpisodeEvaluator:
    """Adapt foil commands and force observations to an episode evaluator.

    Args:
        env: The standard experiment environment.
        action_topic: Topic accepting normalized joint angles.
        actuator_node: Component receiving candidate reset commands.
        forces_topic: Observation topic carrying lift and drag in mN.
        max_angle_deg: Per-joint normalization scales from the actuator config.
        action_mapping: Normalized-control mapping used by the foil.
        wall_limit_mm: The foil's configured tip clearance.

    Returns:
        An evaluator holding one pose per episode and returning mean forces
        and their standard deviations.
    """
    actions = JointActionMap(
        (
            np.asarray(foil_config.load_foil_config().max_angle_deg)
            if max_angle_deg is None
            else max_angle_deg
        ),
        action_mapping=action_mapping,
        wall_limit_mm=wall_limit_mm,
    )

    def policy(params: Params) -> dict[str, Any]:
        angles = np.array([float(params[j]) for j in foil_config.JOINTS])
        return {action_topic: actions.encode(angles).astype(np.float32)}

    def summarize(samples: Sequence[EpisodeSample]) -> TeamScores:
        forces = np.array(
            [sample.observation[forces_topic] for sample in samples]
        )
        return {
            "lift_mn": float(forces[:, 0].mean()),
            "drag_mn": float(forces[:, 1].mean()),
            "lift_std_mn": float(forces[:, 0].std()),
            "drag_std_mn": float(forces[:, 1].std()),
        }

    return EpisodeEvaluator(
        env,
        policy=policy,
        summarize=summarize,
        reset_steps=lambda params: [
            [
                (
                    actuator_node,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "position",
                            "values": policy(params)[action_topic],
                            "wait": True,
                        },
                    ),
                )
            ]
        ],
    )


def launch_beacon_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run a BEACON search as the foil experiment agent.

    Args:
        config: BEACON's agent config: ``env_wrapper_config``,
            ``forces_topic``,
            ``foil``, ``artifacts_dir`` and ``beacon``, the
            settings passed on to BEACON.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    artifacts_dir = Path(config["artifacts_dir"])
    foil = ActuatorConfigKstx06Plus.from_config(config["foil"])
    objective = config.get("objective")
    if objective is not None and objective not in foil_config.OBJECTIVES:
        raise ValueError(f"Unknown foil objective: {objective!r}")
    settings = foil_config.beacon_config(
        artifacts_dir,
        foil=foil,
        outputs=(
            ("mean_reward",)
            if objective == "mean_reward"
            else foil_config.OUTPUTS
        ),
        **config["beacon"],
    )
    solver = cast(
        "BeaconSolver",
        SOLVERS["beacon"](
            settings,
            admissible=partial(
                tip_within_limit, wall_limit_mm=foil.wall_limit_mm
            ),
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
            max_angle_deg=np.asarray(foil.max_angle_deg),
            action_mapping=foil.action_mapping,
            wall_limit_mm=foil.wall_limit_mm,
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

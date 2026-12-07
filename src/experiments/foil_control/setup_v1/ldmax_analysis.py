"""Search from earlier trials and measure each new pose in an episode.

Scores use all filtered force observations and rewards from the episode.
Reset moves directly from the last pose to the next candidate and settles
there. Warm-start measurements should use comparable conditions and
measurement settings. Like the search's own picks, only warm-start poses the
foil's soft wall leaves alone enter the model.
"""

from __future__ import annotations

import signal
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from experiments.foil_control.setup_v1.metrics import force_statistics
from experiments.open_loop_optimization.foil_v1 import config as foil_config
from experiments.open_loop_optimization.foil_v1 import ldmax
from experiments.open_loop_optimization.shared.episode import (
    EpisodeEvaluator as PolicyEpisodeEvaluator,
)
from experiments.open_loop_optimization.shared.episode import (
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.solvers import SOLVERS
from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
    Trial,
)
from flowgames.actuation.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesCmd
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

if TYPE_CHECKING:
    from experiments.open_loop_optimization.shared.solvers.beacon import (
        BeaconSolver,
    )

logger = gg.get_logger(
    "flowgames.experiments.foil_control.ldmax_analysis",
    scope="flowgames.experiments.foil_control.ldmax_analysis",
)

__all__ = [
    "EpisodeEvaluator",
    "episode_scores",
    "launch_ldmax_analysis_agent",
]


def episode_scores(rows: np.ndarray, rewards: np.ndarray) -> TeamScores:
    """An episode's scores, from all its observations and rewards.

    Args:
        rows: The episode observations, rows of (time, lift, drag).
        rewards: Their rewards.

    Returns:
        Reading count, force means and spreads, and mean reward.
        Empty measurements produce NaN statistics.
    """
    mean_reward = float(rewards.mean()) if len(rewards) else np.nan
    return {**force_statistics(rows[:, 1:]), "mean_reward": mean_reward}


class EpisodeEvaluator:
    """Measure filtered forces and rewards after settling at a pose."""

    def __init__(
        self,
        env: Any,
        *,
        action_topic: str,
        actuator_node: str,
        forces_topic: str,
    ) -> None:
        """Configure action forwarding and episode measurements.

        Args:
            env: Experiment environment.
            action_topic: Joint command topic.
            actuator_node: Component receiving candidate reset commands.
            forces_topic: Observed lift and drag topic.
        """
        self._forces_topic = forces_topic

        def policy(params: Params) -> dict[str, np.ndarray]:
            return {
                action_topic: foil_config.trial_action(params).astype(
                    np.float32
                )
            }

        self._episode = PolicyEpisodeEvaluator(
            env,
            policy=policy,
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

    def __call__(self, params: Params) -> TeamScores:
        """Return force statistics and mean reward for one pose.

        Args:
            params: Normalized controls, keyed by action channel.

        Returns:
            Episode scores, with NaN statistics when no steps were counted.
        """
        return episode_scores(*self.measure(params))

    def measure(self, params: Params) -> tuple[np.ndarray, np.ndarray]:
        """Measure all observations, excluding the repeated terminal sample.

        Args:
            params: Normalized controls, keyed by action channel.

        Returns:
            Rows of elapsed time, lift and drag, and the corresponding rewards.
        """
        rows, rewards = [], []
        for sample in self._episode.samples(params):
            rows.append(
                (
                    sample.info["episode_elapsed_s"],
                    *sample.observation[self._forces_topic],
                )
            )
            rewards.append(sample.reward)
        return np.asarray(rows, dtype=float).reshape(-1, 3), np.asarray(rewards)


def launch_ldmax_analysis_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run an episode-based search initialized from earlier trials.

    Earlier trials whose pose the foil's soft wall would move are left out:
    their forces were measured at the pose it moved them to.

    Args:
        config: Resolved actuator, measurement and solver settings, the
            foil node's actuator settings (``foil``), and the foil
            objective: lift over drag by default, the mean reward of an
            ``objective=`` preset, or None to keep exploring.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    artifacts_dir = Path(config["artifacts_dir"])
    objective = config.get("objective", ldmax.OBJECTIVE)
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
    earlier = foil_config.read_trials(Path(config["warm_start"]))
    start = foil_config.held_trials(earlier, foil)
    if len(start) < len(earlier):
        logger.warning(
            f"Left {len(earlier) - len(start)} of {len(earlier)} warm-start "
            "trials out of the model: the foil's soft wall would move their "
            "poses, so their forces belong to other poses."
        )
    solver = cast(
        "BeaconSolver",
        SOLVERS["beacon"](
            settings,
            admissible=foil_config.admissible(foil),
            objective=(
                None if objective is None else foil_config.OBJECTIVES[objective]
            ),
            objective_name=objective or "objective",
            start=start,
        ),
    )

    env = make_env(env_wrapper_config, agents_config, network_config)
    try:
        evaluator = EpisodeEvaluator(
            env,
            action_topic=action_topic,
            actuator_node=config["actuator_node"],
            forces_topic=config["forces_topic"],
        )
        try:
            solver.run(evaluator)
        finally:
            _report_search(artifacts_dir, solver.trials)
    except (FlowGamesRunDoneError, IncompleteEpisodeError) as error:
        logger.warning(
            f"Analysis interrupted; completed trials are saved. {error}"
        )
    finally:
        try:
            env.finish_run()
        finally:
            env.close()


def _report_search(artifacts_dir: Path, trials: Sequence[Trial]) -> None:
    """Write progress from completed trials.

    Args:
        artifacts_dir: The search's output folder.
        trials: Completed measurements from this search.
    """
    if not trials:
        return
    ldmax.log_report(trials)
    logger.info(ldmax.describe(trials, artifacts_dir))

"""Pose oracle for foil_control: one pose, held every step.

The foil's counterpart of drag_control's scripted-sine oracle: a known
policy driven through the unchanged environment, reset and reward, so the
whole chain, from the joints through NeuralFoil and the load cell to the
reward, can be checked with no learning in the loop. Holding the offline
optimum, every settled step's reward should read its lift over drag.

Each episode is summed up at its end, in the log and, when the config
names a ``summary_path``, as one JSON line in that file: its steps, its
mean reward, and the mean over its second half, once the joints have
long arrived. The step that ends an episode is not counted: it brings no
reward of its own.
"""

from __future__ import annotations

import json
import signal
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.actuation.hw.kstx06plus.config import JOINT_ANGLE_LIMIT_DEG
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

logger = gg.get_logger(
    "flowgames.experiments.foil_control.pose_oracle",
    scope="flowgames.experiments.foil_control.pose_oracle",
)

__all__ = ["episode_summary", "launch_pose_oracle"]


def episode_summary(episode: int, rewards: list[float]) -> dict[str, Any]:
    """One episode's summary: its steps, mean reward and settled mean.

    Args:
        episode: The episode's number, from 0.
        rewards: Its per-step rewards, in order.

    Returns:
        ``episode``, ``steps``, ``mean_reward`` and
        ``settled_mean_reward``, the mean over the second half.
    """
    settled = rewards[len(rewards) // 2 :]
    return {
        "episode": episode,
        "steps": len(rewards),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "settled_mean_reward": float(np.mean(settled)) if settled else 0.0,
    }


def launch_pose_oracle(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Hold one pose every step until the run is over.

    Args:
        config: The pose oracle's config: ``env_wrapper_config``,
            ``pose_deg`` (7 angles, FlowGames' degrees) and an optional
            ``summary_path``.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    # The joints take each target as a fraction of their +/-5 deg.
    action = (
        np.asarray(config["pose_deg"], dtype=np.float32) / JOINT_ANGLE_LIMIT_DEG
    )
    summary_path = config.get("summary_path")

    env = make_env(env_wrapper_config, agents_config, network_config)
    episode = 0
    try:
        env.reset()
        rewards: list[float] = []
        while True:
            _, reward, terminated, truncated, _ = env.step(
                {action_topic: action.copy()}
            )
            if not (terminated or truncated):
                rewards.append(float(reward))
            else:
                # The step that ends an episode brings no new reward: the
                # wrapper repeats the last one, so it is not counted.
                summary = episode_summary(episode, rewards)
                logger.info(
                    f"pose oracle episode {episode}: mean reward "
                    f"{summary['mean_reward']:+.3f}, settled "
                    f"{summary['settled_mean_reward']:+.3f}, over "
                    f"{summary['steps']} steps"
                )
                if summary_path is not None:
                    with Path(summary_path).open("a") as file:
                        file.write(json.dumps(summary) + "\n")
                episode += 1
                env.reset()
                rewards = []
    except FlowGamesRunDoneError:
        logger.info(f"pose oracle run over after {episode} episode(s).")
    finally:
        env.close()

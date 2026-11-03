"""Pose oracle for foil_control: one pose, held every step.

The foil's counterpart of drag_control's scripted-sine oracle: a fixed
policy driven through the unchanged environment, reset and reward, so the
whole chain, from the joints through the load cell to the reward, can be
checked with no learning in the loop. Once the joints have arrived, every
step's reward is the held pose's lift over drag.

Episode summaries are Goggles metrics: step count, mean reward, and mean
reward over the second half. The terminal sample repeats the preceding
reward and is excluded.
"""

from __future__ import annotations

import signal
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

logger = gg.get_logger(
    "flowgames.experiments.foil_control.pose_oracle",
    scope="flowgames.experiments.foil_control.pose_oracle",
    with_metrics=True,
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
            ``pose_deg`` and ``max_angle_deg`` (per-joint degrees).
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    # The joints take each target as a fraction of their range.
    action = np.asarray(config["pose_deg"], dtype=np.float32) / np.asarray(
        config["max_angle_deg"], dtype=np.float32
    )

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
                logger.push(summary, step=episode, name="oracle_episode")
                episode += 1
                env.reset()
                rewards = []
    except FlowGamesRunDoneError:
        logger.info(f"pose oracle run over after {episode} episode(s).")
    finally:
        env.close()

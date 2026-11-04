"""Sinusoidal and static baselines through the experiment environment.

Commands follow ``bias + amp * sin(2 pi freq_hz t)``. Bias may be a scalar
or one value per actuator; zero amplitude holds a constant command. Reset
options are supplied before each episode, and every fresh reward contributes
to the episode summary.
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
    "flowgames.experiments.oracle",
    scope="flowgames.experiments.oracle",
    with_metrics=True,
)

__all__ = ["launch_oracle_agent"]


def launch_oracle_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Drive each actuator with a sine and its configured constant bias.

    The sine's phase advances one tick of ``steps_hz`` per environment
    step and restarts at each episode boundary, mirroring the open-loop
    sine agents. The run ends when the environment's episode budget is
    exhausted.

    Args:
        config: Agent config with ``env_wrapper_config`` and ``sine``
            parameters (``amp``, scalar or per-actuator ``bias``, ``freq_hz``).
            Oscillating commands require ``steps_hz``, the environment step
            rate. Optional ``reset_options`` are sent before each episode.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    amp = float(config["sine"]["amp"])
    bias = np.asarray(config["sine"]["bias"], dtype=np.float32)
    freq_hz = float(config["sine"]["freq_hz"])
    steps_hz = float(config["steps_hz"]) if freq_hz != 0.0 else 1.0

    action_descriptions: dict[str, Any] = env_wrapper_config[
        "action_descriptions"
    ]
    action_topic = str(next(iter(action_descriptions)))
    action_dim = int(action_descriptions[action_topic]["size"])

    def policy(step: int) -> dict[str, Any]:
        phase = 2.0 * np.pi * freq_hz * step / steps_hz
        command = bias + amp * np.sin(phase)
        return {action_topic: np.full(action_dim, command, dtype=np.float32)}

    env = make_env(env_wrapper_config, agents_config, network_config)
    episode = 0
    try:
        while True:
            _, info = env.reset(options=config.get("reset_options"))
            rewards = (
                [float(info["reward"])]
                if info.get("reward") is not None
                else []
            )
            step = 0
            while True:
                _, reward, terminated, truncated, _ = env.step(policy(step))
                if terminated or truncated:
                    break
                rewards.append(reward)
                step += 1
            mean = sum(rewards) / len(rewards) if rewards else 0.0
            logger.info(
                f"oracle episode {episode}: mean per-step reward "
                f"{mean:+.4f} over {len(rewards)} steps "
                f"(sine amp={amp} bias={bias} freq_hz={freq_hz})"
            )
            logger.dictionary(
                "episode",
                {
                    "episode": episode,
                    "steps": len(rewards),
                    "mean_reward": mean,
                },
                step=episode,
            )
            episode += 1
    except FlowGamesRunDoneError:
        logger.info(f"oracle run over after {episode} episode(s).")
    finally:
        env.close()

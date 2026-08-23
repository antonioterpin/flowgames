"""Scripted-sine oracle agent for drag_control experiments.

The RL analogue of the open-loop debug grid: the known-optimal
open-loop policy driven through the *unchanged* environment, reset,
and reward plumbing, so signs, dilution, and the reference subtraction
can be judged with zero learning in the loop. Each episode's mean
per-step reward is logged at episode end -- the number the protocol's
calibration steps read.
"""

from __future__ import annotations

import math
import signal
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

logger = gg.get_logger(
    "flowgames.experiments.drag_control.oracle",
    scope="flowgames.experiments.drag_control.oracle",
)

__all__ = ["launch_oracle_agent"]


def launch_oracle_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Drive every commanded cylinder with one fixed sine.

    The sine's phase advances one tick of ``steps_hz`` per environment
    step and restarts at each episode boundary, mirroring the open-loop
    sine agents. The run ends when the environment's episode budget is
    exhausted.

    Args:
        config: Oracle config with ``env_wrapper_config``, the ``sine``
            parameters (``amp``, ``freq_hz``), and ``steps_hz`` (the
            env-side step rate the phase advances at).
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    amp = float(config["sine"]["amp"])
    freq_hz = float(config["sine"]["freq_hz"])
    steps_hz = float(config["steps_hz"])

    action_descriptions: dict[str, Any] = env_wrapper_config[
        "action_descriptions"
    ]
    action_topic = str(next(iter(action_descriptions)))
    action_dim = int(action_descriptions[action_topic]["size"])

    env = make_env(env_wrapper_config, agents_config, network_config)
    episode = 0
    try:
        env.reset()
        step = 0
        rewards: list[float] = []
        while True:
            command = amp * math.sin(2.0 * math.pi * freq_hz * step / steps_hz)
            action = np.full(action_dim, command, dtype=np.float32)
            _, reward, terminated, truncated, _ = env.step(
                {action_topic: action}
            )
            rewards.append(float(reward))
            step += 1
            if terminated or truncated:
                mean = sum(rewards) / len(rewards) if rewards else 0.0
                logger.info(
                    f"oracle episode {episode}: mean per-step reward "
                    f"{mean:+.4f} over {len(rewards)} steps "
                    f"(sine amp={amp} freq_hz={freq_hz})"
                )
                episode += 1
                env.reset()
                step = 0
                rewards = []
    except FlowGamesRunDoneError:
        logger.info(f"oracle run over after {episode} episode(s).")
    finally:
        env.close()

"""Agents config for rl_quieting (setup_v1).

The shared single agent (:mod:`experiments.shared.agents_config`): it
observes the motor speeds, its previous action and its optional
observations (the flow grid, the filtered torque), and is scored by the
image-based flow reward.
"""

from __future__ import annotations

from collections.abc import Collection

from experiments.rl_quieting.setup_v1.configs.network import Topics
from experiments.shared.agents_config import (
    Agents,
    build_single_agent_config,
)
from flowgames.agents.types import AgentsConfig, ObservationSpec

__all__ = ["Agents", "build_agents_config"]


def build_agents_config(
    *,
    observations: Collection[str],
    reward_fn: str,
    viewer_obs_spec: ObservationSpec | None = None,
    viewer_reward_key: str | None = None,
) -> AgentsConfig:
    """Build the :class:`AgentsConfig` for the single rl_quieting agent.

    Args:
        observations: The agent's optional observation topics.
        reward_fn: The agent's key into the run's reward registry.
        viewer_obs_spec: The viewer agent's observation spec, or ``None``
            when the run has no viewer.
        viewer_reward_key: The viewer's reward key; set exactly with
            ``viewer_obs_spec``.

    Returns:
        The agents config, the agent scored by ``reward_fn``.
    """
    config = build_single_agent_config(
        topics=Topics,
        observations=observations,
        reward_spec=[Topics.VISION_FLOW],
        viewer_obs_spec=viewer_obs_spec,
        viewer_reward_key=viewer_reward_key,
    )
    return config.update(
        agents={
            **config.agents,
            Agents.AGENT_0: config.agents[Agents.AGENT_0].update(
                reward_fn=reward_fn
            ),
        }
    )

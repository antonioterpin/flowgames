"""Oracle (scripted-sine baseline) config builder for rl_quieting."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from experiments.rl_quieting.setup_v1.configs.agents import Agents
from experiments.rl_quieting.setup_v1.configs.network import Nodes, Topics
from experiments.shared.agent_builders import build_oracle_config
from experiments.shared.sine import SineSpec


def build_oracle_agent_config(
    *,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    sine: SineSpec,
) -> dict[str, Any]:
    """Build the oracle config driving every cylinder with ``sine``.

    Args:
        action_dim: Agent action dimension (the cylinder count).
        motor_speed_dim: Width of the agent's motor-speed observation
            (all published motors).
        observations: The agent's selected observation topics.
        flow_shape: Shape of the observation flow grid.
        sine: The validated sine every cylinder follows.

    Returns:
        The oracle agent config dict.
    """
    return build_oracle_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=action_dim,
        motor_speed_dim=motor_speed_dim,
        observations=observations,
        flow_shape=flow_shape,
        sine=sine,
    )

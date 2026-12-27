"""Oracle agent config builder for drag_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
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
    """Build the scripted-sine oracle config for the v1 setup.

    Args:
        action_dim: Agent action dimension (the layout's cylinder
            count); every cylinder gets the same sine.
        motor_speed_dim: Width of the published motor-speed array (the
            layout's full motor count).
        observations: The agent's optional observation topics (the flow
            grid, the filtered torque).
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        sine: The validated sine every cylinder follows.

    Returns:
        The oracle agent config dict for the v1 drag_control setup.
    """
    return build_oracle_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=action_dim,
        motor_speed_dim=motor_speed_dim,
        observations=observations,
        include_default_feedback=False,
        flow_shape=flow_shape,
        sine=sine,
    )

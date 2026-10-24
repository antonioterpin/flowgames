"""Oracle agent config builder for drag_control (setup_v1)."""

from __future__ import annotations

from typing import Any

from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.drag_control.shared.agents_config import (
    drag_control_observations,
)
from experiments.shared.agent_builders import build_oracle_config


def build_oracle_agent_config(
    *,
    action_dim: int,
    motor_speed_dim: int,
    flow_field: bool,
    flow_shape: tuple[int, int, int],
    sine_amp: float,
    sine_freq_hz: float,
) -> dict[str, Any]:
    """Build the scripted-sine oracle config for the v1 setup.

    Args:
        action_dim: Agent action dimension (the layout's cylinder
            count); every cylinder gets the same sine.
        motor_speed_dim: Width of the published motor-speed array (the
            layout's full motor count).
        flow_field: Whether the agent observes the flow grid.
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        sine_amp: Normalized sine amplitude in [-1, 1].
        sine_freq_hz: Sine frequency in Hz.

    Returns:
        The oracle agent config dict for the v1 drag_control setup.
    """
    return build_oracle_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=action_dim,
        motor_speed_dim=motor_speed_dim,
        observations=drag_control_observations(
            topics=Topics, flow_field=flow_field
        ),
        flow_shape=flow_shape,
        sine_amp=sine_amp,
        sine_freq_hz=sine_freq_hz,
    )

"""Oracle agent config builder for drag_control (setup_v0)."""

from __future__ import annotations

from typing import Any

from experiments.drag_control.setup_v0.configs.agents import Agents
from experiments.drag_control.setup_v0.configs.network import Nodes, Topics
from experiments.drag_control.shared.agents_config import (
    drag_control_observations,
)
from experiments.shared.agent_builders import build_oracle_config

# The v0 setup has a single agent-commanded cylinder, so the action
# dimension is fixed at 1 (propellers are baseline-only, on a separate node).
_ACTION_DIM: int = 1
# The cylinder node is the single-motor Maxon, so its published speed is
# one entry wide.
_MOTOR_SPEED_DIM: int = 1


def build_oracle_agent_config(
    *,
    flow_field: bool,
    flow_shape: tuple[int, int, int],
    sine_amp: float,
    sine_freq_hz: float,
) -> dict[str, Any]:
    """Build the scripted-sine oracle config for the v0 setup.

    Args:
        flow_field: Whether the agent observes the flow grid.
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        sine_amp: Normalized sine amplitude in [-1, 1].
        sine_freq_hz: Sine frequency in Hz.

    Returns:
        The oracle agent config dict for the v0 drag_control setup.
    """
    return build_oracle_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=_ACTION_DIM,
        motor_speed_dim=_MOTOR_SPEED_DIM,
        observations=drag_control_observations(
            topics=Topics, flow_field=flow_field
        ),
        flow_shape=flow_shape,
        sine_amp=sine_amp,
        sine_freq_hz=sine_freq_hz,
    )

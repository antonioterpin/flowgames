"""Oracle agent config builder for drag_control (setup_v0)."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from experiments.drag_control.setup_v0.configs.agents import Agents
from experiments.drag_control.setup_v0.configs.network import Nodes, Topics
from experiments.shared.agent_builders import build_oracle_config
from experiments.shared.sine import SineSpec

# The v0 setup has a single agent-commanded cylinder, so the action
# dimension is fixed at 1 (propellers are baseline-only, on a separate node).
_ACTION_DIM: int = 1
# The cylinder node is the single-motor Maxon, so its published speed is
# one entry wide.
_MOTOR_SPEED_DIM: int = 1


def build_oracle_agent_config(
    *,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    sine: SineSpec,
) -> dict[str, Any]:
    """Build the scripted-sine oracle config for the v0 setup.

    Args:
        observations: The agent's optional observation topics (the flow
            grid, the filtered torque).
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        sine: The validated sine every cylinder follows.

    Returns:
        The oracle agent config dict for the v0 drag_control setup.
    """
    return build_oracle_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=_ACTION_DIM,
        motor_speed_dim=_MOTOR_SPEED_DIM,
        observations=observations,
        include_default_feedback=False,
        flow_shape=flow_shape,
        sine=sine,
    )

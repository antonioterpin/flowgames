"""Dreamer agent config builder for drag_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.drag_control.shared.agents_config import (
    drag_control_observations,
)
from experiments.shared.agent_builders import build_dreamer_config


def build_dreamer_agent_config(
    *,
    action_dim: int,
    motor_speed_dim: int,
    flow_field: bool,
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
    model_load_path: str | None = None,
    dreamer_configs: Sequence[str] | None = None,
    dreamer_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Dreamer agent config for ``action_dim`` cylinders.

    Args:
        action_dim: Agent action dimension (the agent-commanded cylinder
            count); propellers are not commanded by the agent.
        motor_speed_dim: Width of the published motor-speed array (the
            motor node's motor count).
        flow_field: Whether the agent observes the flow grid.
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path to persist the trained model.
        logdir: Dreamer log directory.
        model_load_path: Optional checkpoint to resume from.
        dreamer_configs: Dreamer config blocks merged in order; the shared
            default selection when omitted.
        dreamer_overrides: Dotted Dreamer config keys applied last.

    Returns:
        The Dreamer agent config dict for the drag_control run.
    """
    return build_dreamer_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=action_dim,
        motor_speed_dim=motor_speed_dim,
        observations=drag_control_observations(
            topics=Topics, flow_field=flow_field
        ),
        flow_shape=flow_shape,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=model_save_path,
        logdir=logdir,
        model_load_path=model_load_path,
        dreamer_configs=dreamer_configs,
        dreamer_overrides=dreamer_overrides,
    )

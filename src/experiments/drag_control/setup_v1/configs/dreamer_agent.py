"""Dreamer agent config builder for drag_control (setup_v1)."""

from __future__ import annotations

from typing import Any

from experiments.drag_control.common.agent_builders import (
    build_dreamer_drag_control_config,
)
from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics


def build_dreamer_agent_config(
    *,
    action_dim: int,
    flow_field: bool,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
) -> dict[str, Any]:
    """Build Dreamer agent config for ``action_dim`` cylinders.

    Args:
        action_dim: Agent action dimension (the agent-commanded cylinder
            count); propellers are not commanded by the agent.
        flow_field: Whether the agent observes the flow grid.
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path to persist the trained model.
        logdir: Dreamer log directory.

    Returns:
        The Dreamer agent config dict for the drag_control run.
    """
    return build_dreamer_drag_control_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=action_dim,
        flow_field=flow_field,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=model_save_path,
        logdir=logdir,
    )

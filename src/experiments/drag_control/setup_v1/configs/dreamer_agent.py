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
    n_total: int,
    flow_field: bool,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
) -> dict[str, Any]:
    """Build Dreamer agent config for ``n_total`` motors.

    Args:
        n_total: Total number of motors (sets the agent action dim).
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
        n_total=n_total,
        flow_field=flow_field,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=model_save_path,
        logdir=logdir,
    )

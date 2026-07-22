"""Dreamer agent config builder for drag_control (setup_v0)."""

from __future__ import annotations

from typing import Any

from experiments.drag_control.common.agent_builders import (
    build_dreamer_drag_control_config,
)
from experiments.drag_control.setup_v0.configs.agents import Agents
from experiments.drag_control.setup_v0.configs.network import Nodes, Topics

# The v0 rig has a single agent-commanded cylinder, so the action
# dimension is fixed at 1 (propellers are baseline-only, on a separate node).
_ACTION_DIM: int = 1


def build_dreamer_agent_config(
    *,
    flow_field: bool,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
) -> dict[str, Any]:
    """Build Dreamer agent config for the single-cylinder v0 rig.

    Args:
        flow_field: Whether the agent observes the flow grid.
        max_episodes: Maximum number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        model_save_path: Path to persist the trained model.
        logdir: Dreamer log directory.

    Returns:
        The Dreamer agent config dict for the v0 drag_control setup.
    """
    return build_dreamer_drag_control_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=_ACTION_DIM,
        flow_field=flow_field,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=model_save_path,
        logdir=logdir,
    )

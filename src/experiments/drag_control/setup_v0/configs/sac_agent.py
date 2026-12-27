"""SAC agent config builder for drag_control setup_v0."""

from collections.abc import Collection
from typing import Any

from experiments.drag_control.setup_v0.configs.agents import Agents
from experiments.drag_control.setup_v0.configs.network import Nodes, Topics
from experiments.shared.agent_builders import build_sac_config


def build_sac_agent_config(
    *,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    learning_starts: int = 100,
    train_batch_size: int = 256,
    gradient_steps: int = -1,
    buffer_size: int = 1_000_000,
    model_load_path: str | None = None,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Build SAC config for the single-cylinder setup."""
    return build_sac_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=1,
        motor_speed_dim=1,
        observations=observations,
        include_default_feedback=False,
        flow_shape=flow_shape,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=model_save_path,
        learning_starts=learning_starts,
        train_batch_size=train_batch_size,
        gradient_steps=gradient_steps,
        buffer_size=buffer_size,
        model_load_path=model_load_path,
        eval_only=eval_only,
    )

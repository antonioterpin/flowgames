"""SAC agent config builder for drag_control setup_v1."""

from typing import Any

from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.drag_control.shared.agents_config import (
    drag_control_observations,
)
from experiments.shared.agent_builders import build_sac_config


def build_sac_agent_config(
    *,
    action_dim: int,
    motor_speed_dim: int,
    flow_field: bool,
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
    """Build SAC config for the resolved motor layout."""
    return build_sac_config(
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
        learning_starts=learning_starts,
        train_batch_size=train_batch_size,
        gradient_steps=gradient_steps,
        buffer_size=buffer_size,
        model_load_path=model_load_path,
        eval_only=eval_only,
    )

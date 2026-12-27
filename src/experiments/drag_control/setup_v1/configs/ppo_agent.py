"""PPO agent config builder for drag_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.shared.agent_builders import build_ppo_config


def build_ppo_agent_config(
    *,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    train_epochs_per_episode: int = 10,
    train_batch_size: int = 64,
    model_save_path: str,
    model_load_path: str | None = None,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Build PPO agent config for ``action_dim`` cylinders.

    Args:
        action_dim: Agent action dimension (the agent-commanded cylinder
            count); propellers are not commanded by the agent.
        motor_speed_dim: Width of the published motor-speed array (the
            motor node's motor count).
        observations: The agent's optional observation topics (the flow
            grid, the filtered torque).
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Number of steps per episode.
        train_epochs_per_episode: PPO optimization passes over each episode.
        train_batch_size: PPO minibatch size used during episode training.
        model_save_path: Path to persist the trained model.
        model_load_path: Optional saved model to evaluate or resume from.
        eval_only: Run deterministic episodes instead of training.

    Returns:
        The PPO agent config dict for the drag_control run.
    """
    return build_ppo_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=action_dim,
        motor_speed_dim=motor_speed_dim,
        observations=observations,
        include_default_feedback=False,
        flow_shape=flow_shape,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        train_epochs_per_episode=train_epochs_per_episode,
        train_batch_size=train_batch_size,
        model_save_path=model_save_path,
        model_load_path=model_load_path,
        eval_only=eval_only,
    )

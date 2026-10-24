"""PPO agent config builder for drag_control (setup_v0)."""

from __future__ import annotations

from typing import Any

from experiments.drag_control.setup_v0.configs.agents import Agents
from experiments.drag_control.setup_v0.configs.network import Nodes, Topics
from experiments.drag_control.shared.agents_config import (
    drag_control_observations,
)
from experiments.shared.agent_builders import build_ppo_config

# The v0 setup has a single agent-commanded cylinder, so the action
# dimension is fixed at 1 (propellers are baseline-only, on a separate node).
_ACTION_DIM: int = 1
# The cylinder node is the single-motor Maxon, so its published speed is
# one entry wide.
_MOTOR_SPEED_DIM: int = 1


def build_ppo_agent_config(
    *,
    flow_field: bool,
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    train_epochs_per_episode: int = 10,
    train_batch_size: int = 64,
    model_save_path: str,
    model_load_path: str | None = None,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Build PPO agent config for the single-cylinder v0 setup.

    Args:
        flow_field: Whether the agent observes the flow grid.
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        max_episodes: Maximum number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        train_epochs_per_episode: PPO optimization passes over each episode.
        train_batch_size: PPO minibatch size used during episode training.
        model_save_path: Path to persist the trained model.
        model_load_path: Optional saved model to evaluate or resume from.
        eval_only: Run deterministic episodes instead of training.

    Returns:
        The PPO agent config dict for the v0 drag_control setup.
    """
    return build_ppo_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=_ACTION_DIM,
        motor_speed_dim=_MOTOR_SPEED_DIM,
        observations=drag_control_observations(
            topics=Topics, flow_field=flow_field
        ),
        flow_shape=flow_shape,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        train_epochs_per_episode=train_epochs_per_episode,
        train_batch_size=train_batch_size,
        model_save_path=model_save_path,
        model_load_path=model_load_path,
        eval_only=eval_only,
    )

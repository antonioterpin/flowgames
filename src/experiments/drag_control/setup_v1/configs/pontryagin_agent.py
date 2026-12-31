"""Pontryagin agent config builder for drag_control (setup_v1)."""

from collections.abc import Collection
from typing import Any

from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.shared.agent_builders import build_pontryagin_config


def build_pontryagin_agent_config(
    *,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    seed: int,
    initial_std: float,
    lr: float,
    std: float,
    s0: float,
    alpha: float,
    reward_augmentation: str = "instantaneous",
) -> dict[str, Any]:
    """Build Pontryagin agent config for the v1 setup.

    Args:
        action_dim: Number of agent-controlled cylinders.
        motor_speed_dim: Width of the motor-speed observation.
        observations: Selected observation topics (flow, torque, motor speed,
            and previous action).
        flow_shape: Shape of the published flow grid.
        max_episodes: Number of optimizer iterations.
        max_steps_per_episode: Action trajectory horizon.
        model_save_path: Path to persist the optimized trajectory.
        seed: Random seed for trajectory optimization.
        initial_std: Standard deviation of the initial action trajectory.
        lr: Trajectory optimizer learning rate.
        std: Action perturbation standard deviation.
        s0: RLS initial regularization scale.
        alpha: RLS forgetting factor.
        reward_augmentation: Reward state, ``instantaneous`` or ``cumulative``.

    Returns:
        Pontryagin agent config dict for the drag_control run.

    Raises:
        ValueError: If an observation topic is unsupported.
    """
    return build_pontryagin_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=action_dim,
        motor_speed_dim=motor_speed_dim,
        observations=observations,
        flow_shape=flow_shape,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=model_save_path,
        seed=seed,
        initial_std=initial_std,
        lr=lr,
        std=std,
        s0=s0,
        alpha=alpha,
        reward_augmentation=reward_augmentation,
    )

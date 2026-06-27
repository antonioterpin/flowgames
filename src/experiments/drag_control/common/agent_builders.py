"""Shared PPO / Dreamer agent config builders for drag_control.

Both setup_v0 and setup_v1 build the same agent config shape for
drag_control; they differ only in:

- the concrete ``Topics`` / ``Nodes`` / ``Agents`` symbols (setup-
  specific Hydra configs / hardware topology), and
- the number of motors driving the action dimension (v0 always has
  1 cylinder, v1 has 1-N motors).

Call sites pass their setup-specific enums and the resolved
``n_total``; the builders return the dict the downstream agent process
consumes.
"""

from __future__ import annotations

from typing import Any

from flowgames.utils import POLLING_TIME_S

__all__ = [
    "build_dreamer_drag_control_config",
    "build_ppo_drag_control_config",
]


def _obs_shapes(
    *,
    topics: Any,
    n_total: int,
    flow_field: bool,
) -> dict[str, tuple[int, ...]]:
    """Build the observation-shape map for the drag_control agent.

    Args:
        topics: Setup-specific ``Topics`` class supplying the
            ``TORQUE_FILTERED``, ``MOTOR_SPEED``, ``PREVIOUS_ACTION``,
            and ``VISION_FLOW`` topic-name constants.
        n_total: Number of motors, i.e. the previous-action dimension.
        flow_field: If True, add the optical flow grid shape.

    Returns:
        Mapping from observation topic name to its array shape.
    """
    shapes: dict[str, tuple[int, ...]] = {
        topics.TORQUE_FILTERED: (1,),
        topics.MOTOR_SPEED: (1,),
        topics.PREVIOUS_ACTION: (n_total,),
    }
    if flow_field:
        shapes[topics.VISION_FLOW] = (16, 16, 2)
    return shapes


def _env_wrapper_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    n_total: int,
    flow_field: bool,
    obs_polling_freq: float,
) -> dict[str, Any]:
    """Build the env-wrapper config block shared by both agent builders.

    Args:
        topics: Setup-specific ``Topics`` class supplying the action and
            observation topic-name constants.
        nodes: Setup-specific ``Nodes`` class supplying the env node
            name.
        agents: Setup-specific ``Agents`` class supplying the agent id.
        n_total: Number of motors, i.e. the action dimension.
        flow_field: Whether the agent observes the optical flow grid.
        obs_polling_freq: Observation polling frequency in Hz.

    Returns:
        The env-wrapper config dict nested under ``env_wrapper_config``.
    """
    return {
        "agent_id": agents.AGENT_0,
        "env_node_name": nodes.ENV,
        "obs_polling_freq": obs_polling_freq,
        "action_descriptions": {
            topics.MOTOR_ACTION: {
                "type": "continuous",
                "size": n_total,
            }
        },
        "obs_shapes": _obs_shapes(
            topics=topics, n_total=n_total, flow_field=flow_field
        ),
    }


def build_ppo_drag_control_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    n_total: int,
    flow_field: bool,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
) -> dict[str, Any]:
    """Build the PPO agent config dict for drag_control.

    ``topics`` / ``nodes`` / ``agents`` are setup-specific classes with
    attribute constants consumed by the builder--see the callers in
    each setup's ``configs/ppo_agent.py`` for the required attributes.

    Args:
        topics: Setup-specific ``Topics`` class supplying topic-name
            constants (see :func:`_obs_shapes` and
            :func:`_env_wrapper_config` for the attributes consumed).
        nodes: Setup-specific ``Nodes`` class supplying the env node
            name.
        agents: Setup-specific ``Agents`` class supplying the agent id.
        n_total: Number of motors, i.e. the action dimension.
        flow_field: Whether the agent observes the optical flow grid.
        max_episodes: Number of training episodes; with
            ``max_steps_per_episode`` sets ``total_timesteps``.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path where the trained model is saved.

    Returns:
        The PPO agent config dict consumed by the agent process.
    """
    return {
        "env_wrapper_config": _env_wrapper_config(
            topics=topics,
            nodes=nodes,
            agents=agents,
            n_total=n_total,
            flow_field=flow_field,
            obs_polling_freq=30.0,
        ),
        "total_timesteps": max_episodes * max_steps_per_episode,
        "policy": "MlpPolicy",
        "model_save_path": model_save_path,
    }


def build_dreamer_drag_control_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    n_total: int,
    flow_field: bool,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
) -> dict[str, Any]:
    """Build the Dreamer agent config dict for drag_control.

    ``topics`` / ``nodes`` / ``agents`` are setup-specific classes with
    attribute constants consumed by the builder--see the callers in
    each setup's ``configs/dreamer_agent.py`` for the required
    attributes.

    Args:
        topics: Setup-specific ``Topics`` class supplying topic-name
            constants (see :func:`_obs_shapes` and
            :func:`_env_wrapper_config` for the attributes consumed).
        nodes: Setup-specific ``Nodes`` class supplying the env node
            name.
        agents: Setup-specific ``Agents`` class supplying the agent id.
        n_total: Number of motors, i.e. the action dimension.
        flow_field: Whether the agent observes the optical flow grid.
        max_episodes: Number of training episodes; with
            ``max_steps_per_episode`` sets ``total_timesteps``.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path where the trained model is saved.
        logdir: Directory for Dreamer training logs.

    Returns:
        The Dreamer agent config dict consumed by the agent process.
    """
    total_timesteps = max_episodes * max_steps_per_episode
    return {
        "env_wrapper_config": _env_wrapper_config(
            topics=topics,
            nodes=nodes,
            agents=agents,
            n_total=n_total,
            flow_field=flow_field,
            obs_polling_freq=1.0 / POLLING_TIME_S,
        ),
        "total_timesteps": total_timesteps,
        "verbose": 1,
        "model_save_path": model_save_path,
        "dreamer_configs": ["flowgames", "size25m"],
        "logdir": logdir,
        "steps": total_timesteps,
        "save_every": 0,
    }

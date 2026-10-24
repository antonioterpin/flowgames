"""Agents config for foil_control (setup_v1).

One agent, ``agent0``, sees the foil's measured joint angles (7, degrees)
and the load cell's lift and drag (2, mN), and commands the 7 joint
targets, each in [-1, 1]: +/-1 is the joints' +/-5 deg. It does not see
its previous action: the measured angles already show where the joints
are going. The run's ``mode`` names the reward it is scored by.

Each builder below makes ``agent0``'s process config for one agent type,
and every type sees and commands the same.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    JOINT_ANGLE_LIMIT_DEG,
)
from flowgames.agents.types import AgentsConfig


class Agents:
    """Agent names used in foil control."""

    AGENT_0 = "agent0"


ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"

# The rate the joints and the load cell publish at, so the agent's steps.
_PUBLISH_HZ: float = 30.0
# 3x the publishers, as drag_control polls: a fresh sample is noticed
# within a third of its period.
_OBS_POLLING_HZ: float = 3 * _PUBLISH_HZ

_N_JOINTS: int = len(FOIL_JOINT_NODES)

# What the agent sees, in this order: the joint angles, then [lift, drag].
_OBS_SHAPES: dict[str, tuple[int, ...]] = {
    Topics.FOIL_JOINT_ANGLES: (_N_JOINTS,),
    Topics.LOADCELL_FORCES: (2,),
}


def build_agents_config(mode: str) -> AgentsConfig:
    """Build the environment's view of the run's one agent.

    Args:
        mode: The reward the agent is scored by, a key of the reward
            registry.

    Returns:
        The :class:`AgentsConfig` for ``agent0``, async on observations
        and actions as drag_control's agent is.
    """
    return AgentsConfig.make(
        env_agent_rpc_port=ENV_AGENT_RPC_PORT,
        env_agent_server_name=ENV_AGENT_SERVER_NAME,
        obs_barrier=False,
        async_obs_agents={Agents.AGENT_0},
        async_action_agents={Agents.AGENT_0},
        game={Agents.AGENT_0: mode},
        obs_specs={Agents.AGENT_0: list(_OBS_SHAPES)},
        video_logs=None,
    )


def _env_wrapper_config() -> dict[str, Any]:
    """The agent's side of the bridge: what it observes and commands.

    Returns:
        The env-wrapper config dict nested under ``env_wrapper_config``.
    """
    return {
        "agent_id": Agents.AGENT_0,
        "env_node_name": Nodes.ENV,
        "obs_polling_freq": _OBS_POLLING_HZ,
        "action_descriptions": {
            Topics.FOIL_TARGET_ANGLES: {
                "type": "continuous",
                "size": _N_JOINTS,
            }
        },
        "obs_shapes": dict(_OBS_SHAPES),
    }


def build_ppo_agent_config(
    *,
    max_episodes: int,
    max_steps_per_episode: int,
    train_epochs_per_episode: int,
    train_batch_size: int,
    model_save_path: str,
    model_load_path: str | None = None,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Build the PPO agent config dict for foil_control.

    Args:
        max_episodes: Number of training episodes; with
            ``max_steps_per_episode`` sets ``total_timesteps``.
        max_steps_per_episode: Number of steps per episode.
        train_epochs_per_episode: PPO optimization passes over each episode.
        train_batch_size: PPO minibatch size used during episode training.
        model_save_path: Path where the trained model is saved.
        model_load_path: Optional saved model to evaluate or resume from.
        eval_only: Run deterministic episodes from ``model_load_path``
            instead of training.

    Returns:
        The PPO agent config dict consumed by the agent process.
    """
    return {
        "env_wrapper_config": _env_wrapper_config(),
        "total_timesteps": max_episodes * max_steps_per_episode,
        "train_epochs_per_episode": train_epochs_per_episode,
        "train_batch_size": train_batch_size,
        "policy": "MlpPolicy",
        "model_save_path": model_save_path,
        "model_load_path": model_load_path,
        "eval_only": eval_only,
    }


def build_dreamer_agent_config(
    *,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
    dreamer_configs: Sequence[str],
    dreamer_overrides: Mapping[str, Any] | None = None,
    model_load_path: str | None = None,
) -> dict[str, Any]:
    """Build the Dreamer agent config dict for foil_control.

    Dreamer runs through the shared Dreamer agent
    (``experiments.shared.agents.dreamer``).

    Args:
        max_episodes: Number of training episodes; with
            ``max_steps_per_episode`` sets the run's steps.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path where the trained model is saved.
        logdir: Directory for Dreamer's logs and checkpoints.
        dreamer_configs: Dreamer config blocks merged in order, from the
            fork's ``configs.yaml`` (model sizes) and the shared overlay
            (``flowgames``).
        dreamer_overrides: Dreamer config keys applied after the blocks.
        model_load_path: Optional checkpoint of a previous run to resume
            from.

    Returns:
        The Dreamer agent config dict consumed by the agent process.
    """
    total_timesteps = max_episodes * max_steps_per_episode
    return {
        "env_wrapper_config": _env_wrapper_config(),
        "total_timesteps": total_timesteps,
        "steps": total_timesteps,
        "verbose": 1,
        "model_save_path": model_save_path,
        "logdir": logdir,
        "dreamer_configs": list(dreamer_configs),
        "dreamer_overrides": dict(dreamer_overrides or {}),
        # The wall-clock checkpoint timer stays off: the shared agent saves
        # its checkpoints at episode boundaries.
        "save_every": 0,
        "model_load_path": model_load_path,
    }


def build_beacon_agent_config(
    *,
    settle_s: float,
    window_s: float,
    wall_limit_mm: float,
    artifacts_dir: str,
    beacon: Mapping[str, Any],
) -> dict[str, Any]:
    """Build BEACON's agent config for foil_control.

    BEACON measures one pose at a time through the same bridge as every
    agent here: it holds the pose's targets for ``settle_s``, then
    averages the load cell's forces over ``window_s``, both counted in
    the agent's steps.

    Args:
        settle_s: Seconds a pose is held before it is measured.
        window_s: Seconds its forces are averaged over.
        wall_limit_mm: How far link 7's tip may reach either side of the
            centreline, mm.
        artifacts_dir: Where the campaign's files are written.
        beacon: BEACON's settings, such as ``budget`` and ``seed``.

    Returns:
        The agent config dict consumed by the agent process.
    """
    return {
        "env_wrapper_config": _env_wrapper_config(),
        "settle_steps": round(settle_s * _PUBLISH_HZ),
        "window_steps": round(window_s * _PUBLISH_HZ),
        "forces_topic": Topics.LOADCELL_FORCES,
        "wall_limit_mm": wall_limit_mm,
        "artifacts_dir": artifacts_dir,
        "beacon": dict(beacon),
    }


def build_pose_oracle_config(
    *, pose_deg: Sequence[float], summary_path: str | None = None
) -> dict[str, Any]:
    """Build the pose oracle's config: one pose, held every step.

    Args:
        pose_deg: The 7 joint angles to hold, FlowGames' degrees, each
            within the joints' +/-5 deg.
        summary_path: File each episode's summary is appended to, as one
            JSON line; none when ``None``.

    Returns:
        The pose oracle's config dict consumed by the agent process.

    Raises:
        ValueError: If the pose is not 7 finite angles within +/-5 deg.
    """
    pose = [float(angle) for angle in pose_deg]
    if len(pose) != _N_JOINTS or not all(
        math.isfinite(angle) and abs(angle) <= JOINT_ANGLE_LIMIT_DEG
        for angle in pose
    ):
        raise ValueError(
            f"pose_deg must be {_N_JOINTS} finite angles within "
            f"+/-{JOINT_ANGLE_LIMIT_DEG} deg, got {list(pose_deg)}."
        )
    return {
        "env_wrapper_config": _env_wrapper_config(),
        "pose_deg": pose,
        "summary_path": summary_path,
    }

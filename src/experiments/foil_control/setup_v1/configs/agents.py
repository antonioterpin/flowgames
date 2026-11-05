"""Agents config for foil_control (setup_v1).

One agent, ``agent0``, sees the foil's measured joint angles (7, degrees)
and the load cell's lift and drag (2, mN), and commands the 7 joint
targets, each in [-1, 1], scaled by the actuator's per-joint angle limits.
The run's ``mode`` selects the reward function.

Each builder below makes ``agent0``'s process config for one agent type,
and every type sees and commands the same.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.repeatability import ldmax_trial
from experiments.open_loop_optimization.foil_v1.config import (
    JOINTS,
    OBJECTIVES,
    OUTPUTS,
    read_trials,
)
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.shared.kstx06plus import tip_within_limit
from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesCmd


class Agents:
    """Agent names used in foil control."""

    AGENT_0 = "agent0"


ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"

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
        obs_specs={
            Agents.AGENT_0: [
                {"topic": topic, "include_age": False} for topic in _OBS_SHAPES
            ]
        },
        reward_specs={Agents.AGENT_0: [Topics.LOADCELL_FORCES]},
        video_logs=None,
    )


def _env_wrapper_config(obs_polling_freq: float) -> dict[str, Any]:
    """The agent's side of the bridge: what it observes and commands.

    Args:
        obs_polling_freq: Observation polling rate from the run configuration.

    Returns:
        The env-wrapper config dict nested under ``env_wrapper_config``.

    Raises:
        ValueError: If the polling rate is nonpositive or nonfinite.
    """
    if not np.isfinite(obs_polling_freq) or obs_polling_freq <= 0:
        raise ValueError("obs_polling_freq must be positive and finite.")
    return {
        "agent_id": Agents.AGENT_0,
        "env_node_name": Nodes.ENV,
        "obs_polling_freq": obs_polling_freq,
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
    obs_polling_freq: float,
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
        obs_polling_freq: Observation polling rate from the run configuration.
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
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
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
    obs_polling_freq: float,
    max_episodes: int,
    max_steps_per_episode: int,
    logdir: str,
    dreamer_configs: Sequence[str],
    dreamer_overrides: Mapping[str, Any] | None = None,
    model_load_path: str | None = None,
) -> dict[str, Any]:
    """Build the Dreamer agent config dict for foil_control.

    Dreamer runs through the shared Dreamer agent
    (``experiments.shared.agents.dreamer``).

    Args:
        obs_polling_freq: Observation polling rate from the run configuration.
        max_episodes: Number of training episodes; with
            ``max_steps_per_episode`` sets the run's steps.
        max_steps_per_episode: Number of steps per episode.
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
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "total_timesteps": total_timesteps,
        "steps": total_timesteps,
        "verbose": 1,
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
    obs_polling_freq: float,
    foil_config: Mapping[str, Any],
    artifacts_dir: str,
    beacon: Mapping[str, Any],
    objective: str | None = None,
) -> dict[str, Any]:
    """Build the BEACON agent configuration for foil_control.

    Args:
        obs_polling_freq: Observation polling rate from the run configuration.
        foil_config: Actuator configuration, including pose constraints.
        artifacts_dir: Output directory for trial records and reports.
        beacon: Solver settings, such as ``budget`` and ``seed``.
        objective: Named force objective, or None to explore outcomes.

    Returns:
        The agent config dict consumed by the agent process.

    """
    if objective is not None and objective not in OBJECTIVES:
        raise ValueError(f"Unknown foil objective: {objective!r}")
    return {
        "actuator_node": Nodes.FOIL,
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "forces_topic": Topics.LOADCELL_FORCES,
        "foil": dict(foil_config),
        "artifacts_dir": artifacts_dir,
        "beacon": dict(beacon),
        "objective": objective,
    }


def _pose_config(
    pose_deg: Sequence[float],
    obs_polling_freq: float,
    foil_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate physical joint angles and normalize them for the actuator."""
    foil = ActuatorConfigKstx06Plus.from_config(dict(foil_config))
    if foil.joint_nodes != FOIL_JOINT_NODES:
        raise ValueError("Pose agents require all joints in joint order.")
    limits = cast(tuple[float, ...], foil.max_angle_deg)
    pose = [float(angle) for angle in pose_deg]
    if len(pose) != _N_JOINTS or not all(
        np.isfinite(angle) and abs(angle) <= limit
        for angle, limit in zip(pose, limits, strict=True)
    ):
        raise ValueError(
            f"pose_deg must be {_N_JOINTS} finite angles within "
            f"max_angle_deg={limits}, got {list(pose_deg)}."
        )
    if not tip_within_limit(pose, foil.wall_limit_mm):
        raise ValueError(
            f"pose_deg exceeds wall_limit_mm={foil.wall_limit_mm}; "
            "the actuator would scale the requested pose."
        )
    bias = [angle / limit for angle, limit in zip(pose, limits, strict=True)]
    return {
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "pose_deg": pose,
        "pose_action": bias,
        "max_angle_deg": limits,
    }


def build_static_agent_config(
    *,
    pose_deg: Sequence[float],
    obs_polling_freq: float,
    foil_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Configure a zero-amplitude sine and reset commands for one foil pose."""
    pose = _pose_config(pose_deg, obs_polling_freq, foil_config)
    action = pose["pose_action"]
    return {
        **pose,
        "sine": {"amp": 0.0, "bias": action, "freq_hz": 0.0},
        "reset_options": {
            "reset_steps": [
                [
                    (
                        Nodes.FOIL,
                        FlowGamesCmd(
                            command="set_actuators",
                            data={
                                "actuation_mode": "position",
                                "values": action,
                                "wait": True,
                            },
                        ),
                    )
                ]
            ]
        },
    }


def build_pose_replay_config(
    *,
    pose_deg: Sequence[float],
    obs_polling_freq: float,
    foil_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Configure the replay agent to hold one validated foil pose."""
    pose = _pose_config(pose_deg, obs_polling_freq, foil_config)
    return {
        **pose,
        "agent_id": Agents.AGENT_0,
        "action_topic": Topics.FOIL_TARGET_ANGLES,
        "motor_names": list(JOINTS),
        "action_format": "vector",
        "on_exhausted": "hold",
        "events": {
            joint: [(0.0, value)]
            for joint, value in zip(JOINTS, pose["pose_action"], strict=True)
        },
    }


def build_repeatability_agent_config(
    *,
    beacon_run: str,
    obs_polling_freq: float,
    foil_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Configure the replay agent to hold the best recorded foil pose.

    Args:
        beacon_run: Run folder containing measured trials.
        obs_polling_freq: Environment observation polling rate.
        foil_config: Resolved actuator settings used to validate the pose.

    Returns:
        Replay settings and the selected trial for the run metadata.
    """
    trial = ldmax_trial(Path(beacon_run))
    pose = [float(trial.params[joint]) for joint in JOINTS]
    replay = build_pose_replay_config(
        pose_deg=pose,
        obs_polling_freq=obs_polling_freq,
        foil_config=foil_config,
    )
    return {
        **replay,
        "source_trial": {
            "run": beacon_run,
            "trial_id": trial.trial_id,
            "params": trial.params,
            "scores": trial.scores,
        },
    }


def build_ldmax_analysis_agent_config(
    *,
    warm_start: str,
    foil_config: Mapping[str, Any],
    obs_polling_freq: float,
    artifacts_dir: str,
    beacon: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate earlier measurements and configure an episode-based search.

    Args:
        warm_start: Folder containing the source trial artifacts.
        foil_config: Resolved actuator limits and connection settings.
        obs_polling_freq: Observation polling rate.
        artifacts_dir: Destination for new trials and reports.
        beacon: Shared solver settings; budget counts new measurements.

    Returns:
        Agent process configuration.

    Raises:
        ValueError: If source trials or measurement settings are invalid.
    """
    budget = beacon.get("budget")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 2:
        raise ValueError(
            f"budget must be a whole number of at least 2, got {budget!r}."
        )
    trials = read_trials(Path(warm_start))
    measured = [
        t
        for t in trials
        if all(
            isinstance(t.scores.get(o), (int, float))
            and np.isfinite(t.scores[o])
            for o in OUTPUTS
        )
    ]
    if len(measured) < 2:
        raise ValueError(
            f"The warm start has {len(measured)} measured poses; "
            "at least 2 are required."
        )
    for trial in trials:
        if set(trial.params) != set(JOINTS):
            raise ValueError(
                f"Warm-start trial {trial.trial_id} "
                "must contain all joint angles."
            )
        build_pose_replay_config(
            pose_deg=[trial.params[joint] for joint in JOINTS],
            obs_polling_freq=obs_polling_freq,
            foil_config=foil_config,
        )
    return {
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "actuator_node": Nodes.FOIL,
        "forces_topic": Topics.LOADCELL_FORCES,
        "foil": dict(foil_config),
        "artifacts_dir": artifacts_dir,
        "warm_start": warm_start,
        "beacon": {"init_size": 2, **beacon},
    }


def build_unsteady_search_agent_config(
    *,
    reject_deg: float,
    foil_config: Mapping[str, Any],
    obs_polling_freq: float,
    artifacts_dir: str,
    log_path: str,
    average_readings: int,
    window_readings: int,
    beacon: Mapping[str, Any],
) -> dict[str, Any]:
    """Configure episode measurements of force fluctuations.

    Args:
        reject_deg: Maximum observed joint deviation for model inclusion.
        foil_config: Resolved actuator settings and per-joint limits.
        obs_polling_freq: Observation polling rate.
        artifacts_dir: Destination for trials and reports.
        log_path: Source of raw force readings.
        average_readings: Samples in each preliminary moving average.
        window_readings: Moving averages in each standard deviation.
        beacon: Shared search settings.

    Returns:
        Agent process configuration.

    Raises:
        ValueError: If measurement or solver settings are invalid.
    """
    if not (np.isfinite(reject_deg) and reject_deg > 0):
        raise ValueError(
            f"reject_deg must be a positive angle, got {reject_deg!r}."
        )
    for name, value, least in (
        ("average_readings", average_readings, 1),
        ("window_readings", window_readings, 2),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < least
        ):
            raise ValueError(
                f"{name} must be a whole number of at least {least}, got "
                f"{value!r}."
            )
    budget = beacon.get("budget")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 2:
        raise ValueError(
            f"budget must be a whole number of at least 2, got {budget!r}."
        )
    init_size = beacon.get("init_size")
    if (
        isinstance(init_size, bool)
        or not isinstance(init_size, int)
        or not 2 <= init_size <= budget
    ):
        raise ValueError(
            f"init_size must be a whole number from 2 to the budget, "
            f"{budget}, got {init_size!r}."
        )
    return {
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "actuator_node": Nodes.FOIL,
        "forces_topic": Topics.LOADCELL_FORCES,
        "joints_topic": Topics.FOIL_JOINT_ANGLES,
        "reject_deg": reject_deg,
        "foil": dict(foil_config),
        "artifacts_dir": artifacts_dir,
        "log_path": log_path,
        "average_readings": average_readings,
        "window_readings": window_readings,
        "beacon": dict(beacon),
    }

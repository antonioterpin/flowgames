"""Agents config for foil_control (setup_v1).

One agent, ``agent0``, sees the foil's measured joint angles (7, degrees)
and the load cell's lift and drag (2, mN), and commands the 7 joint
targets, each in [-1, 1], scaled by the actuator's per-joint angle limits.
The observation omits the previous action and includes the measured angles.
The run's ``mode`` selects the reward function.

Each builder below makes ``agent0``'s process config for one agent type,
and every type sees and commands the same.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.repeatability import ldmax_pose
from experiments.open_loop_optimization.foil_v1.campaign import JOINTS
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.shared.kstx06plus import tip_within_limit
from flowgames.agents.types import AgentsConfig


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
        obs_specs={Agents.AGENT_0: list(_OBS_SHAPES)},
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
    if not math.isfinite(obs_polling_freq) or obs_polling_freq <= 0:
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
        obs_polling_freq: Observation polling rate from the run configuration.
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
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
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
    obs_polling_freq: float,
    settle_s: float,
    window_s: float,
    sample_hz: float,
    foil_config: Mapping[str, Any],
    artifacts_dir: str,
    beacon: Mapping[str, Any],
    raw_log_path: str | None = None,
) -> dict[str, Any]:
    """Build the BEACON agent configuration for foil_control.

    Use the shared observation and action configuration. Convert the
    settling and averaging durations to steps at the device publication
    rate.

    Args:
        obs_polling_freq: Observation polling rate from the run configuration.
        settle_s: Settling time before force measurement, in seconds.
        window_s: Force averaging duration, in seconds.
        sample_hz: Effective observation rate used to convert durations.
        foil_config: Actuator configuration, including pose constraints.
        artifacts_dir: Output directory for trial records and reports.
        beacon: Solver settings, such as ``budget`` and ``seed``.
        raw_log_path: Optional raw readings used instead of published forces.

    Returns:
        The agent config dict consumed by the agent process.

    Raises:
        ValueError: If timing settings are invalid or the averaging window
            is shorter than one observation step.
    """
    if (
        not math.isfinite(sample_hz)
        or sample_hz <= 0
        or not math.isfinite(settle_s)
        or settle_s < 0
        or not math.isfinite(window_s)
        or window_s <= 0
    ):
        raise ValueError(
            "BEACON requires valid sample and pose timing settings."
        )
    if round(window_s * sample_hz) < 1:
        raise ValueError("window_s must cover at least one observation step.")
    return {
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "settle_steps": round(settle_s * sample_hz),
        "window_steps": round(window_s * sample_hz),
        "forces_topic": Topics.LOADCELL_FORCES,
        "foil": dict(foil_config),
        "artifacts_dir": artifacts_dir,
        "beacon": dict(beacon),
        "raw_log_path": raw_log_path,
    }


def build_pose_oracle_config(
    *,
    pose_deg: Sequence[float],
    obs_polling_freq: float,
    foil_config: Mapping[str, Any],
    summary_path: str | None = None,
) -> dict[str, Any]:
    """Build the pose oracle's config: one pose, held every step.

    Args:
        obs_polling_freq: Observation polling rate from the run configuration.
        pose_deg: Geometric joint angles in degrees.
        foil_config: Actuator settings used to validate and normalize the pose.
        summary_path: File each episode's summary is appended to, as one
            JSON line; none when ``None``.

    Returns:
        The pose oracle's config dict consumed by the agent process.

    Raises:
        ValueError: If the pose or actuator configuration is invalid.
    """
    foil = ActuatorConfigKstx06Plus.from_config(dict(foil_config))
    if foil.joint_nodes != FOIL_JOINT_NODES:
        raise ValueError("The pose oracle requires all joints in joint order.")
    limits = cast(tuple[float, ...], foil.max_angle_deg)
    pose = [float(angle) for angle in pose_deg]
    if len(pose) != _N_JOINTS or not all(
        math.isfinite(angle) and abs(angle) <= limit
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
    return {
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "pose_deg": pose,
        "max_angle_deg": limits,
        "summary_path": summary_path,
    }


def build_repeatability_agent_config(
    *,
    beacon_run: str,
    trials: int,
    settle_s: float,
    window_s: float,
    neutral_s: float,
    rpm: float,
    obs_polling_freq: float,
    sample_hz: float,
    foil_config: Mapping[str, Any],
    raw_log_path: str,
    out_dir: str,
    run_dir: str,
) -> dict[str, Any]:
    """Build replay and measurement settings for the repeatability preset.

    Select the recorded pose with the highest ratio of mean lift to drag.
    Convert settling, measurement and neutral-rest durations to steps at
    the effective observation rate. Validate the pose against the resolved
    actuator limits before starting any devices.

    Args:
        beacon_run: The BEACON run's output folder.
        trials: How many times the pose is measured.
        settle_s: Seconds the pose is held before its window.
        window_s: Seconds of readings each trial keeps.
        neutral_s: Seconds the foil rests at neutral after each window.
        rpm: Propeller speed recorded in the report metadata.
        obs_polling_freq: Configured observation polling rate.
        sample_hz: Effective observation rate for phase durations.
        foil_config: Resolved actuator settings for pose validation.
        raw_log_path: The load cell's raw log, every reading it gets.
        out_dir: The test's folder, in the BEACON run's.
        run_dir: The test's own run folder.

    Returns:
        The test's config dict consumed by the agent process.

    Raises:
        ValueError: If the BEACON run has no measured trial, its pose is
            outside the actuator limits, ``trials`` is
            not a positive whole number, or a phase rounds to no steps.
    """
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError(
            f"trials must be a positive whole number, got {trials!r}."
        )
    for name, value in (
        ("settle_s", settle_s),
        ("window_s", window_s),
        ("neutral_s", neutral_s),
    ):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive time, got {value!r}.")
    ldmax = ldmax_pose(Path(beacon_run))
    pose = list(ldmax.pose_deg)
    oracle = build_pose_oracle_config(
        pose_deg=pose,
        obs_polling_freq=obs_polling_freq,
        foil_config=foil_config,
    )
    if not math.isfinite(sample_hz) or sample_hz <= 0:
        raise ValueError("sample_hz must be positive and finite.")
    steps = {
        "settle_steps": round(settle_s * sample_hz),
        "window_steps": round(window_s * sample_hz),
        "neutral_steps": round(neutral_s * sample_hz),
    }
    for phase, count in steps.items():
        if count < 1:
            duration = phase.replace("_steps", "_s")
            raise ValueError(
                f"{duration} must cover at least one observation step."
            )
    return {
        "env_wrapper_config": oracle["env_wrapper_config"],
        "action_topic": next(
            iter(oracle["env_wrapper_config"]["action_descriptions"])
        ),
        "motor_names": list(JOINTS),
        "action_format": "vector",
        "clock": "steps",
        "on_exhausted": "hold",
        "events": {
            joint: [
                (0, angle / scale),
                (steps["settle_steps"] + steps["window_steps"], 0.0),
            ]
            for joint, angle, scale in zip(
                JOINTS, pose, oracle["max_angle_deg"], strict=True
            )
        },
        "pose_deg": pose,
        "max_angle_deg": oracle["max_angle_deg"],
        **steps,
        "episodes": trials,
        "raw_log_path": raw_log_path,
        "out_dir": out_dir,
        "test": {
            "beacon_run": beacon_run,
            "ldmax": ldmax.as_dict(),
            "rpm": rpm,
            "trials": trials,
            "settle_s": settle_s,
            "window_s": window_s,
            "neutral_s": neutral_s,
            "max_angle_deg": oracle["max_angle_deg"],
            "foil": dict(foil_config),
            "sample_hz": sample_hz,
            "run_dir": run_dir,
        },
    }

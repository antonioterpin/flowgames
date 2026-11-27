"""Agents config for foil_control (setup_v1).

One agent, ``agent0``, sees the foil's measured joint angles (7, degrees)
and the load cell's lift and drag (2, mN), and commands the 7 joint
controls, each in [-1, 1], mapped to angles by the receiving actuator.
The run's ``mode`` selects the reward function.

PPO and Dreamer support configurable observation additions and removals.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.observations import FoilObservations
from experiments.foil_control.setup_v1.repeatability import best_trial
from experiments.open_loop_optimization.foil_v1.config import (
    ACTIONS,
    OBJECTIVES,
    OUTPUTS,
    action_array,
    read_trials,
    trial_action,
)
from experiments.shared.agents.replay import load_trajectories
from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesCmd


class Agents:
    """Agent names used in foil control."""

    AGENT_0 = "agent0"


ENV_AGENT_RPC_PORT: int = int(os.getenv("FLOWGAMES_AGENT_RPC_PORT", "0"))
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"

_N_JOINTS: int = len(ACTIONS)


def build_agents_config(
    mode: str, observations: FoilObservations | None = None
) -> AgentsConfig:
    """Build the environment's view of the run's one agent.

    Args:
        mode: The reward the agent is scored by, a key of the reward
            registry.
        observations: Optional changes to the default policy inputs.

    Returns:
        The :class:`AgentsConfig` for ``agent0``, async on observations
        and actions as drag_control's agent is.
    """
    sources = (observations or FoilObservations()).sources
    if mode == "mean_lift_to_drag" and Topics.FORCE_MEAN not in sources:
        sources.append(Topics.FORCE_MEAN)
    return AgentsConfig.make(
        env_agent_rpc_port=ENV_AGENT_RPC_PORT,
        env_agent_server_name=ENV_AGENT_SERVER_NAME,
        obs_barrier=False,
        async_obs_agents={Agents.AGENT_0},
        async_action_agents={Agents.AGENT_0},
        game={Agents.AGENT_0: mode},
        obs_specs={
            Agents.AGENT_0: [
                {"topic": topic, "include_age": False} for topic in sources
            ]
        },
        reward_specs={
            Agents.AGENT_0: [
                (
                    Topics.FORCE_MEAN
                    if mode == "mean_lift_to_drag"
                    else Topics.LOADCELL_FORCES
                )
            ]
        },
        video_logs=None,
    )


def _env_wrapper_config(
    obs_polling_freq: float, observations: FoilObservations | None = None
) -> dict[str, Any]:
    """The agent's side of the bridge: what it observes and commands.

    Args:
        obs_polling_freq: Observation polling rate from the run configuration.
        observations: Optional changes to the default policy inputs.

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
        "obs_shapes": (observations or FoilObservations()).shapes,
        **(
            {"observation_transform": observations}
            if observations is not None
            else {}
        ),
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
    observations: FoilObservations | None = None,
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
        observations: Optional changes to the default policy inputs.

    Returns:
        The PPO agent config dict consumed by the agent process.
    """
    return {
        "env_wrapper_config": _env_wrapper_config(
            obs_polling_freq, observations
        ),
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
    observations: FoilObservations | None = None,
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
        observations: Optional changes to the default policy inputs.

    Returns:
        The Dreamer agent config dict consumed by the agent process.
    """
    total_timesteps = max_episodes * max_steps_per_episode
    return {
        "env_wrapper_config": _env_wrapper_config(
            obs_polling_freq, observations
        ),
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
    artifacts_dir: str,
    beacon: Mapping[str, Any],
    foil: Mapping[str, Any],
    objective: str | None = None,
) -> dict[str, Any]:
    """Build the BEACON agent configuration for foil_control.

    Args:
        obs_polling_freq: Observation polling rate from the run configuration.
        artifacts_dir: Output directory for trial records and reports.
        beacon: Solver settings, such as ``budget`` and ``seed``.
        foil: The foil node's actuator settings. BEACON measures only the
            poses its soft wall leaves alone.
        objective: Named force objective, ``mean_reward`` to maximize the
            configured reward, or None to explore outcomes.

    Returns:
        The agent config dict consumed by the agent process.

    """
    if objective is not None and objective not in OBJECTIVES:
        raise ValueError(f"Unknown foil objective: {objective!r}")
    return {
        "actuator_node": Nodes.FOIL,
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "forces_topic": Topics.LOADCELL_FORCES,
        "artifacts_dir": artifacts_dir,
        "beacon": dict(beacon),
        "foil": dict(foil),
        "objective": objective,
    }


def _action_config(
    action: Sequence[float], obs_polling_freq: float
) -> dict[str, Any]:
    """Validate controls without interpreting the actuator's mapping."""
    return {
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "action": action_array(action).tolist(),
    }


def build_static_agent_config(
    *,
    action: Sequence[float],
    obs_polling_freq: float,
) -> dict[str, Any]:
    """Hold one normalized action during reset and every episode step."""
    controls = _action_config(action, obs_polling_freq)
    action = controls["action"]
    return {
        **controls,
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


def build_action_replay_config(
    *,
    action: Sequence[float],
    obs_polling_freq: float,
    trajectory_path: str | None = None,
    rate_hz: float | None = None,
    on_exhausted: str = "hold",
) -> dict[str, Any]:
    """Replay a file or hold controls, settling at its first action on reset.

    A folder of per-episode files (see ``load_trajectories``) replays a
    recorded run; resets settle at the first file's first action.
    """
    if trajectory_path is not None:
        trajectory = load_trajectories(
            trajectory_path, rate_hz=rate_hz, motor_names=ACTIONS
        )[0]
        initial = trajectory.command_at(0.0)
        action = [initial[joint] for joint in ACTIONS]
    controls = _action_config(action, obs_polling_freq)
    return {
        **controls,
        "agent_id": Agents.AGENT_0,
        "action_topic": Topics.FOIL_TARGET_ANGLES,
        "motor_names": list(ACTIONS),
        "action_format": "vector",
        "on_exhausted": on_exhausted,
        **(
            {"trajectory_path": trajectory_path, "rate_hz": rate_hz}
            if trajectory_path is not None
            else {
                "events": {
                    joint: [(0.0, value)]
                    for joint, value in zip(
                        ACTIONS, controls["action"], strict=True
                    )
                }
            }
        ),
    }


def build_repeatability_agent_config(
    *,
    beacon_run: str,
    obs_polling_freq: float,
    objective: str = "lift_to_drag",
) -> dict[str, Any]:
    """Configure the replay agent to hold the best recorded controls.

    Args:
        beacon_run: Run folder containing measured trials.
        obs_polling_freq: Environment observation polling rate.
        objective: Foil search objective that ranks the trials.

    Returns:
        Replay settings and the selected trial for the run metadata.
    """
    trial = best_trial(Path(beacon_run), objective)
    action = trial_action(trial.params).tolist()
    replay = build_action_replay_config(
        action=action,
        obs_polling_freq=obs_polling_freq,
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
    obs_polling_freq: float,
    artifacts_dir: str,
    beacon: Mapping[str, Any],
    foil: Mapping[str, Any],
    objective: str | None = "lift_to_drag",
) -> dict[str, Any]:
    """Validate earlier measurements and configure an episode-based search.

    Args:
        warm_start: Folder containing the source trial artifacts.
        obs_polling_freq: Observation polling rate.
        artifacts_dir: Destination for new trials and reports.
        beacon: Shared solver settings; budget counts new measurements.
        foil: The foil node's actuator settings. The search measures, and
            starts from, only the poses its soft wall leaves alone.
        objective: Foil search objective. ``lift_to_drag`` maximizes the
            ratio of episode-mean forces; ``mean_reward``, set by any
            ``objective=`` preset, maximizes the episode mean of that
            preset's reward, which the source trials must also record.
            None continues the novelty exploration of lift and drag.

    Returns:
        Agent process configuration.

    Raises:
        ValueError: If source trials or measurement settings are invalid.
    """
    if objective is not None and objective not in OBJECTIVES:
        raise ValueError(f"Unknown foil objective: {objective!r}")
    outputs = ("mean_reward",) if objective == "mean_reward" else OUTPUTS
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
            for o in outputs
        )
    ]
    if len(measured) < 2:
        raise ValueError(
            f"The warm start has {len(measured)} measured actions; "
            "at least 2 are required."
        )
    return {
        "env_wrapper_config": _env_wrapper_config(obs_polling_freq),
        "actuator_node": Nodes.FOIL,
        "forces_topic": Topics.LOADCELL_FORCES,
        "artifacts_dir": artifacts_dir,
        "warm_start": warm_start,
        "objective": objective,
        "beacon": {"init_size": 2, **beacon},
        "foil": dict(foil),
    }

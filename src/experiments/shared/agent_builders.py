"""PPO, SAC, oracle and Dreamer configs for a single cylinder-commanding agent.

drag_control (both setups) and rl_quieting build the same agent config
shape; they differ only in:

- the concrete ``Topics`` / ``Nodes`` / ``Agents`` symbols (setup-
  specific Hydra configs / hardware topology),
- the agent action dimension, which is the number of agent-commanded
  cylinders (setup v0 always has 1 cylinder, v1 has 1-N cylinders). Only
  cylinders are commanded by the agent; propellers hold their reset
  baseline,
- the motor-speed observation width, which follows the motor node:
  v0's Maxon node publishes its one motor, v1's unified MyActuator node
  publishes one entry per motor on the bus, and
- the optional observations (the flow grid, the filtered torque).

Call sites pass their setup-specific enums and the resolved dimensions;
the builders return the dict the downstream agent process consumes. The
flow observation shape follows the composed vision config
(``flow_height`` x ``flow_width`` x 2).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from experiments.shared.sine import SineSpec

__all__ = [
    "DEFAULT_DREAMER_CONFIGS",
    "build_dreamer_config",
    "build_ppo_config",
    "build_sac_config",
]

# Dreamer config blocks a run merges unless the agent config selects others:
# the FlowGames task block (``shared/agents/dreamer/dreamer.yaml``) and the
# 25M-parameter model size from the fork's ``configs.yaml``.
DEFAULT_DREAMER_CONFIGS: tuple[str, ...] = ("flowgames", "size25m")

# Observation polling rate (Hz) for both agents. The env runs at 30 Hz, so
# both PPO and Dreamer poll observations at the same rate. This is a rate, not
# a period: ``1 / POLLING_TIME_S`` here would mean 100 kHz and spin the RPC
# loop every 10 us for no fresher observations.
#
# 3x the 30 Hz publishers (the viewer's pull convention): a fresh sample
# is noticed within a third of its period, so the step cadence tracks
# the publisher rate instead of beating against a same-rate sleep.
_OBS_POLLING_HZ: float = 90.0

# The environment step rate: one step per fresh 30 Hz publisher sample,
# whatever the polling rate above.
_ENV_STEP_HZ: float = 30.0


def _obs_shapes(
    *,
    topics: Any,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
) -> dict[str, tuple[int, ...]]:
    """Build the observation-shape map for the agent.

    Args:
        topics: Setup-specific ``Topics`` class supplying the
            ``TORQUE_FILTERED``, ``MOTOR_SPEED``, ``PREVIOUS_ACTION``,
            and ``VISION_FLOW`` topic-name constants.
        action_dim: Agent action dimension (the agent-commanded cylinder
            count), i.e. the previous-action dimension.
        motor_speed_dim: Width of the published motor-speed array (the
            motor node's motor count).
        observations: The optional observation topics the agent
            sees, any of ``topics.VISION_FLOW`` and
            ``topics.TORQUE_FILTERED``.
        flow_shape: Shape of the published flow grid, from the composed
            vision config.

    Returns:
        Mapping from observation topic name to its array shape.

    Raises:
        ValueError: If an observation is not one the agent can be sent.
    """
    optional: dict[str, tuple[int, ...]] = {
        topics.VISION_FLOW: flow_shape,
        topics.TORQUE_FILTERED: (1,),
    }
    unknown = sorted(set(observations) - set(optional))
    if unknown:
        raise ValueError(
            f"Unknown optional observations {unknown}; expected a subset "
            f"of {sorted(optional)}."
        )
    shapes = {
        topic: shape
        for topic, shape in optional.items()
        if topic in observations
    }
    shapes[topics.MOTOR_SPEED] = (motor_speed_dim,)
    shapes[topics.PREVIOUS_ACTION] = (action_dim,)
    return shapes


def _env_wrapper_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
) -> dict[str, Any]:
    """Build the env-wrapper config block shared by both agent builders.

    Args:
        topics: Setup-specific ``Topics`` class supplying the action and
            observation topic-name constants.
        nodes: Setup-specific ``Nodes`` class supplying the env node
            name.
        agents: Setup-specific ``Agents`` class supplying the agent id.
        action_dim: Agent action dimension (the agent-commanded cylinder
            count).
        motor_speed_dim: Width of the published motor-speed array.
        observations: The optional observation topics the agent
            sees, any of ``topics.VISION_FLOW`` and
            ``topics.TORQUE_FILTERED``.
        flow_shape: Shape of the published flow grid.

    Returns:
        The env-wrapper config dict nested under ``env_wrapper_config``.
    """
    return {
        "agent_id": agents.AGENT_0,
        "env_node_name": nodes.ENV,
        "obs_polling_freq": _OBS_POLLING_HZ,
        "action_descriptions": {
            topics.MOTOR_ACTION: {
                "type": "continuous",
                "size": action_dim,
            }
        },
        "obs_shapes": _obs_shapes(
            topics=topics,
            action_dim=action_dim,
            motor_speed_dim=motor_speed_dim,
            observations=observations,
            flow_shape=flow_shape,
        ),
    }


def build_ppo_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    train_epochs_per_episode: int,
    train_batch_size: int,
    model_save_path: str,
    model_load_path: str | None = None,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Build the PPO agent config dict.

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
        action_dim: Agent action dimension (the agent-commanded cylinder
            count); the propellers are never commanded by the agent.
        motor_speed_dim: Width of the published motor-speed array (the
            motor node's motor count).
        observations: The optional observation topics the agent
            sees, any of ``topics.VISION_FLOW`` and
            ``topics.TORQUE_FILTERED``.
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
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
        "env_wrapper_config": _env_wrapper_config(
            topics=topics,
            nodes=nodes,
            agents=agents,
            action_dim=action_dim,
            motor_speed_dim=motor_speed_dim,
            observations=observations,
            flow_shape=flow_shape,
        ),
        "total_timesteps": max_episodes * max_steps_per_episode,
        "train_epochs_per_episode": train_epochs_per_episode,
        "train_batch_size": train_batch_size,
        "policy": "MlpPolicy",
        "model_save_path": model_save_path,
        "model_load_path": model_load_path,
        "eval_only": eval_only,
    }


def build_sac_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    learning_starts: int = 100,
    train_batch_size: int = 256,
    gradient_steps: int = -1,
    buffer_size: int = 1_000_000,
    train_freq: tuple[int, str] = (1, "episode"),
    model_load_path: str | None = None,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Build the shared episode-aligned SAC agent configuration.

    SAC collects complete physical episodes and optimizes while FlowGames
    waits for the explicit reset; any SB3 ``train_freq`` is honored by
    running the rounds it would interleave with collection in that window
    instead. The replay buffer persists across episodes in memory and, at
    the end of a run, next to the model archive, from where a resume
    restores it.

    Args:
        topics: Setup-specific ``Topics`` class supplying topic names.
        nodes: Setup-specific ``Nodes`` class supplying the env node name.
        agents: Setup-specific ``Agents`` class supplying the agent id.
        action_dim: Agent action dimension (the commanded cylinder count).
        motor_speed_dim: Width of the published motor-speed array.
        observations: The optional observation topics the agent
            sees, any of ``topics.VISION_FLOW`` and
            ``topics.TORQUE_FILTERED``.
        flow_shape: Shape of the published flow grid.
        max_episodes: Number of training episodes.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path the run persists its model under.
        learning_starts: Transitions collected before optimization starts.
        train_batch_size: SAC minibatch size.
        gradient_steps: SAC updates per training round; ``-1`` uses the
            collected transition count.
        buffer_size: Replay-buffer capacity, which also sizes the
            persisted replay file.
        train_freq: SB3 ``(count, unit)`` training frequency.
        model_load_path: Optional saved model to evaluate or resume from.
        eval_only: Run deterministic episodes from ``model_load_path``
            instead of training.

    Returns:
        The SAC agent config dict consumed by the agent process.
    """
    return {
        "env_wrapper_config": _env_wrapper_config(
            topics=topics,
            nodes=nodes,
            agents=agents,
            action_dim=action_dim,
            motor_speed_dim=motor_speed_dim,
            observations=observations,
            flow_shape=flow_shape,
        ),
        "total_timesteps": max_episodes * max_steps_per_episode,
        "policy": "MlpPolicy",
        "model_save_path": model_save_path,
        "model_load_path": model_load_path,
        "learning_starts": learning_starts,
        "batch_size": train_batch_size,
        "gradient_steps": gradient_steps,
        "buffer_size": buffer_size,
        "train_freq": tuple(train_freq),
        "eval_only": eval_only,
    }


def build_oracle_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    sine: SineSpec,
) -> dict[str, Any]:
    """Build the scripted-sine oracle agent config.

    The oracle drives ``bias + amp * sin(2 pi freq_hz t)`` through the
    unchanged env, reset, and reward plumbing: a no-learning baseline
    (``amp = 0`` holds a constant offset, ``bias = 0`` too holds still)
    and a calibration of the reward path.

    Args:
        topics: Setup-specific ``Topics`` class supplying topic-name
            constants.
        nodes: Setup-specific ``Nodes`` class supplying the env node
            name.
        agents: Setup-specific ``Agents`` class supplying the agent id.
        action_dim: Agent action dimension (the agent-commanded cylinder
            count); every cylinder gets the same sine.
        motor_speed_dim: Width of the published motor-speed array.
        observations: The optional observation topics the agent
            sees, any of ``topics.VISION_FLOW`` and
            ``topics.TORQUE_FILTERED``.
        flow_shape: Shape of the published flow grid.
        sine: The validated sine (``|amp| + |bias| <= 1``).

    Returns:
        The oracle agent config dict consumed by the agent process.
    """
    return {
        "env_wrapper_config": _env_wrapper_config(
            topics=topics,
            nodes=nodes,
            agents=agents,
            action_dim=action_dim,
            motor_speed_dim=motor_speed_dim,
            observations=observations,
            flow_shape=flow_shape,
        ),
        "sine": {
            "amp": sine.amp,
            "bias": sine.bias,
            "freq_hz": sine.freq_hz,
        },
        # The env-side step rate the sine phase advances at: one complete
        # observation delivery per fresh publisher sample.
        "steps_hz": _ENV_STEP_HZ,
    }


def build_dreamer_config(
    *,
    topics: Any,
    nodes: Any,
    agents: Any,
    action_dim: int,
    motor_speed_dim: int,
    observations: Collection[str],
    flow_shape: tuple[int, int, int],
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
    model_load_path: str | None = None,
    dreamer_configs: Sequence[str] | None = None,
    dreamer_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Dreamer agent config dict.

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
        action_dim: Agent action dimension (the agent-commanded cylinder
            count); the propellers are never commanded by the agent.
        motor_speed_dim: Width of the published motor-speed array (the
            motor node's motor count).
        observations: The optional observation topics the agent
            sees, any of ``topics.VISION_FLOW`` and
            ``topics.TORQUE_FILTERED``.
        flow_shape: Shape of the published flow grid, from the composed
            vision config.
        max_episodes: Number of training episodes; with
            ``max_steps_per_episode`` sets ``total_timesteps``.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path where the trained model is saved.
        logdir: Directory for Dreamer training logs.
        model_load_path: Optional checkpoint of a previous run to resume
            from.
        dreamer_configs: Dreamer config blocks merged in order, from the
            fork's ``configs.yaml`` (model sizes, ``debug``) and the
            FlowGames overlay (``flowgames``, ``policy_sync_episode``);
            :data:`DEFAULT_DREAMER_CONFIGS` when omitted.
        dreamer_overrides: Dotted Dreamer config keys applied after the
            blocks, e.g. ``{"jax.policy_sync_mode": "steps",
            "jax.policy_sync_steps": 50}``.

    Returns:
        The Dreamer agent config dict consumed by the agent process.
    """
    total_timesteps = max_episodes * max_steps_per_episode
    if dreamer_configs is None:
        dreamer_configs = DEFAULT_DREAMER_CONFIGS
    return {
        "env_wrapper_config": _env_wrapper_config(
            topics=topics,
            nodes=nodes,
            agents=agents,
            action_dim=action_dim,
            motor_speed_dim=motor_speed_dim,
            observations=observations,
            flow_shape=flow_shape,
        ),
        "total_timesteps": total_timesteps,
        "verbose": 1,
        "model_save_path": model_save_path,
        "dreamer_configs": list(dreamer_configs),
        "dreamer_overrides": dict(dreamer_overrides or {}),
        "logdir": logdir,
        "steps": total_timesteps,
        # The wall-clock checkpoint timer stays off: checkpoints are an
        # on-reset activity -- the actor signals every episode boundary
        # and the learner saves ckpt/agent (latest) and ckpt/agent_best.
        "save_every": 0,
        "model_load_path": model_load_path,
    }

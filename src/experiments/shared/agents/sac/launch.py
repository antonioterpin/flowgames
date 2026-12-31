"""SAC agent launcher for FlowGames drag-control experiments."""

from __future__ import annotations

import os
import signal
from typing import Any

from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC
from tinyros import TinyNetworkConfig

from experiments.shared.agents.sb3 import (
    DeferredResetDummyVecEnv,
    SaveLatestAndBest,
    evaluate_saved_model,
    learn_during_resets,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.gymnasium_env import make_env
from flowgames.environment.wrappers.utils import SingleTopicActionEnv

from .episode_training import SACEpisodeTrainingStrategy

_VALID_SAC_KWARGS = {
    "learning_rate",
    "buffer_size",
    "learning_starts",
    "batch_size",
    "tau",
    "gamma",
    "train_freq",
    "gradient_steps",
    "action_noise",
    "replay_buffer_class",
    "replay_buffer_kwargs",
    "optimize_memory_usage",
    "ent_coef",
    "target_update_interval",
    "target_entropy",
    "use_sde",
    "sde_sample_freq",
    "use_sde_at_warmup",
    "verbose",
    "device",
}


def replay_buffer_path(model_path: str) -> str:
    """Return the run-level replay-buffer file for a SAC model path.

    A run keeps one buffer, ``<model>_replay_buffer.pkl``: the buffer is
    data rather than a snapshot, so it serves a resume from
    ``<model>_latest`` and ``<model>_best`` alike. Those suffixes and SB3's
    ``.zip`` are stripped before the name is derived.

    Args:
        model_path: The save path or an archive path of the run's model.

    Returns:
        The path of the run's replay-buffer pickle.
    """
    stem = (
        model_path[: -len(".zip")]
        if model_path.endswith(".zip")
        else model_path
    )
    for suffix in ("_latest", "_best"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return f"{stem}_replay_buffer.pkl"


def _create_or_resume_model(
    policy: str,
    training_env: DeferredResetDummyVecEnv,
    sac_kwargs: dict[str, Any],
    load_path: Any,
) -> tuple[SAC, bool]:
    """Create a fresh SAC model or resume one, with its replay when present.

    Args:
        policy: SB3 policy architecture for a fresh model.
        training_env: Deferred-reset environment the model trains on.
        sac_kwargs: SAC constructor keyword arguments for a fresh model.
        load_path: Saved archive to resume from, or a falsy value.

    Returns:
        The model and whether a persisted replay buffer was restored.

    Raises:
        RuntimeError: If SAC model creation or loading fails.
    """
    try:
        if not load_path:
            return SAC(policy=policy, env=training_env, **sac_kwargs), False
        # SB3's archive restores model, optimizer, and counter state but no
        # replay data; the run-level buffer saved next to it does.
        model = SAC.load(str(load_path), env=training_env, device="cpu")
        buffer_path = replay_buffer_path(str(load_path))
        if not os.path.exists(buffer_path):
            return model, False
        model.load_replay_buffer(buffer_path)
        return model, True
    except Exception as error:
        raise RuntimeError(
            f"Failed to create SAC model: {error}\nSAC kwargs:\n{sac_kwargs}"
        ) from error


def launch_sac_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch episode-aligned SAC training (or evaluation) on FlowGames.

    Args:
        config: Agent config from :func:`build_sac_config`:
            ``env_wrapper_config``, ``total_timesteps``, ``model_save_path``,
            optional ``policy``, ``model_load_path``, ``eval_only``, and SAC
            constructor keyword arguments.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.

    Raises:
        ValueError: If a required key is missing, the environment exposes
            more than one action topic, or ``eval_only`` lacks a model.
        RuntimeError: If SAC model creation or loading fails.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    config = dict(config)
    for key in ("env_wrapper_config", "total_timesteps", "model_save_path"):
        if key not in config:
            raise ValueError(f"SAC launcher: missing required key {key!r}.")

    env_config = config.pop("env_wrapper_config")
    total_timesteps = int(config.pop("total_timesteps"))
    model_path = str(config.pop("model_save_path"))
    policy = str(config.pop("policy", "MlpPolicy"))
    load_path = config.pop("model_load_path", None)
    eval_only = bool(config.pop("eval_only", False))
    action_descriptions = env_config["action_descriptions"]
    if len(action_descriptions) != 1:
        raise ValueError("SAC requires exactly one action topic.")
    action_topic = str(next(iter(action_descriptions)))

    env: Any = make_env(env_config, agents_config, network_config)
    if (
        hasattr(env.observation_space, "spaces")
        and policy != "MultiInputPolicy"
    ):
        env = FlattenObservation(env)
    if hasattr(env.action_space, "spaces"):
        env = SingleTopicActionEnv(env, action_topic)

    if eval_only:
        if not load_path:
            raise ValueError(
                "eval requires a saved model: set agent.load_model."
            )
        evaluate_saved_model(
            str(load_path), env, algorithm=SAC, log_name="sac_eval"
        )
        return

    training_env = DeferredResetDummyVecEnv(env)
    sac_kwargs = {
        key: value for key, value in config.items() if key in _VALID_SAC_KWARGS
    }

    model, restored_replay = _create_or_resume_model(
        policy, training_env, sac_kwargs, load_path
    )

    model_dir = os.path.dirname(model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    latest_path = f"{model_path}_latest"
    saver = SaveLatestAndBest(
        latest_path=latest_path,
        best_path=f"{model_path}_best",
        algorithm_name="sac",
    )
    try:
        learn_during_resets(
            SACEpisodeTrainingStrategy(model),
            training_env,
            total_timesteps=total_timesteps,
            callback=saver,
            # A restored buffer continues the run it came from: keep SB3's
            # timestep, episode, and update counters so learning_starts is
            # not served again with random actions on the hardware.
            reset_num_timesteps=not restored_replay,
        )
        model.save(latest_path)
        # Saved once per run, after the run-over signal or the last episode;
        # it is the whole preallocated buffer, so size buffer_size for it.
        model.save_replay_buffer(replay_buffer_path(model_path))
    finally:
        training_env.close()


__all__ = ["launch_sac_agent", "replay_buffer_path"]

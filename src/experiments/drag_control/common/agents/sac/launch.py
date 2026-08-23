"""SAC agent launcher for FlowGames drag-control experiments."""

from __future__ import annotations

import os
import signal
from typing import Any

from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC
from tinyros import TinyNetworkConfig

from experiments.drag_control.common.agents.sb3 import (
    DeferredResetDummyVecEnv,
    SaveLatestAndBest,
    SingleTopicActionEnv,
    learn_during_resets,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.gymnasium_env import make_env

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


def launch_sac_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch episode-aligned SAC training against FlowGames."""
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
    training_env = DeferredResetDummyVecEnv(env)
    sac_kwargs = {
        key: value for key, value in config.items() if key in _VALID_SAC_KWARGS
    }

    try:
        model = (
            # SAC model archives do not contain replay-buffer samples. This
            # restores model/optimizer state while intentionally starting a
            # fresh replay history for the new process.
            SAC.load(str(load_path), env=training_env, device="cpu")
            if load_path
            else SAC(policy=policy, env=training_env, **sac_kwargs)
        )
    except Exception as error:
        raise RuntimeError(
            f"Failed to create SAC model: {error}\nSAC kwargs:\n{sac_kwargs}"
        ) from error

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
        )
        model.save(latest_path)
    finally:
        training_env.close()


__all__ = ["launch_sac_agent"]

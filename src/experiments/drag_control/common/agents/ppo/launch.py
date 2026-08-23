"""PPO agent launcher for FlowGames experiments."""

from __future__ import annotations

import os
import signal
from typing import Any

from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from tinyros import TinyNetworkConfig

from experiments.drag_control.common.agents.sb3 import (
    DeferredResetDummyVecEnv,
    SaveLatestAndBest,
    SingleTopicActionEnv,
    learn_during_resets,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

from .episode_training import PPOEpisodeTrainingStrategy
from .utils import input_checks

# Valid PPO hyperparameter keys that can be passed to PPO constructor
VALID_PPO_KWARGS = {
    "learning_rate",
    "gamma",
    "gae_lambda",
    "clip_range",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
    "verbose",
    "device",
}

PPO_TRAINING_KWARG_MAP = {
    "train_epochs_per_episode": "n_epochs",
    "train_batch_size": "batch_size",
}


def launch_ppo_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch PPO training against FlowGames via the Gymnasium wrapper.

    Args:
        config: Configuration dict. Extracts env_wrapper_config,
            total_timesteps, model_save_path, and policy. Valid PPO
            hyperparameters are filtered and passed to PPO; other keys are
            ignored.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.

    Raises:
        ValueError: If required config keys are missing.
        TypeError: If required config keys have wrong types.
        RuntimeError: If PPO model creation fails.
    """
    # A terminal Ctrl-C delivers SIGINT to the whole foreground process
    # group; the environment orchestrates this agent's shutdown through
    # the run-done signal instead, so the model is saved rather than the
    # process dying mid-rollout.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Validate configuration
    input_checks(config)

    # Copy config to avoid mutating the original
    config = dict(config)

    # Extract config values
    env_wrapper_config: dict[str, Any] = config.pop("env_wrapper_config")
    total_timesteps: int = int(config.pop("total_timesteps"))
    model_path: str = str(config.pop("model_save_path"))
    policy: str = str(config.pop("policy"))
    load_path = config.pop("model_load_path", None)
    eval_only = bool(config.pop("eval_only", False))

    action_descriptions: dict[str, Any] = env_wrapper_config[
        "action_descriptions"
    ]
    action_topic: str = str(next(iter(action_descriptions.keys())))

    base_env: Any = make_env(env_wrapper_config, agents_config, network_config)

    # For Dict observations, use a flat vector unless MultiInputPolicy is
    # requested.
    env: Any = base_env
    if (
        hasattr(env.observation_space, "spaces")
        and policy != "MultiInputPolicy"
    ):
        env = FlattenObservation(env)

    # SB3 PPO does not accept Dict action spaces; adapt single-topic Dict ->
    # Box.
    if hasattr(env.action_space, "spaces"):
        env = SingleTopicActionEnv(env, action_topic)

    if eval_only:
        if not load_path:
            raise ValueError(
                "eval requires a saved model: set agent.load_model."
            )
        _evaluate(str(load_path), env)
        return

    training_env = DeferredResetDummyVecEnv(env)

    # Filter config to only include valid PPO kwargs
    ppo_kwargs = {k: v for k, v in config.items() if k in VALID_PPO_KWARGS}
    ppo_kwargs.update(
        {
            sb3_name: config[experiment_name]
            for experiment_name, sb3_name in PPO_TRAINING_KWARG_MAP.items()
            if experiment_name in config
        }
    )

    try:
        if load_path:
            # Resume: restore weights and optimizer, then train this
            # run's own step budget on top.
            model = PPO.load(str(load_path), env=training_env, device="cpu")
        else:
            model = PPO(policy=policy, env=training_env, **ppo_kwargs)
    except Exception as e:
        raise RuntimeError(
            f"Failed to create PPO model: {e}\nPPO kwargs:\n{ppo_kwargs}"
        ) from e

    model_dir: str = os.path.dirname(model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    # Two rolling artifacts: the newest model at every episode boundary
    # (what an interrupted run leaves behind) and the highest-scoring one.
    latest_path = f"{model_path}_latest"
    best_path = f"{model_path}_best"
    saver = SaveLatestAndBest(
        latest_path=latest_path,
        best_path=best_path,
        algorithm_name="ppo",
    )

    try:
        learn_during_resets(
            PPOEpisodeTrainingStrategy(model),
            training_env,
            total_timesteps=total_timesteps,
            callback=saver,
        )
        model.save(latest_path)
    finally:
        training_env.close()


def _evaluate(load_path: str, env: Any) -> None:
    """Run deterministic episodes from a saved model until the run ends.

    Logs each episode's mean per-step reward in the oracle's format, so
    an evaluated policy reads directly against the calibration tables.

    Args:
        load_path: Path of the saved SB3 model to load.
        env: The wrapped FlowGames environment to roll out in.
    """
    import goggles as gg  # noqa: PLC0415 - logger only used on this path

    logger = gg.get_logger(
        "flowgames.experiments.drag_control.ppo_eval",
        scope="flowgames.experiments.drag_control.ppo_eval",
    )
    model = PPO.load(load_path, env=env, device="cpu")
    episode = 0
    try:
        obs, _ = env.reset()
        rewards: list[float] = []
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(float(reward))
            if terminated or truncated:
                mean = sum(rewards) / len(rewards) if rewards else 0.0
                logger.info(
                    f"eval episode {episode}: mean per-step reward "
                    f"{mean:+.4f} over {len(rewards)} steps"
                )
                episode += 1
                obs, _ = env.reset()
                rewards = []
    except FlowGamesRunDoneError:
        logger.info(f"eval run over after {episode} episode(s).")
    finally:
        env.close()

"""PPO agent launcher for FlowGames experiments."""

from __future__ import annotations

import os
from typing import Any, Protocol, cast

import gymnasium
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env
from flowgames.types import ActionValue

from .utils import input_checks

# Valid PPO hyperparameter keys that can be passed to PPO constructor
VALID_PPO_KWARGS = {
    "learning_rate",
    "n_steps",
    "batch_size",
    "gamma",
    "gae_lambda",
    "clip_range",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
    "verbose",
    "device",
}


class _ActionSpaceWithTopics(Protocol):
    """Protocol for action spaces exposing per-topic subspaces."""

    spaces: dict[str, gymnasium.Space]


class _SingleTopicActionEnv(gymnasium.Wrapper):
    """Expose a single-topic Box action space for SB3.

    FlowGames wrappers expose a Dict action space keyed by topic names.
    For PPO experiments controlling one action topic, this adapter presents
    a plain Box action to PPO and remaps it back to Dict format.
    """

    def __init__(self, env: Any, action_topic: str) -> None:
        """Wrap a FlowGames env and expose only one action topic as Box.

        Args:
            env: FlowGames environment exposing a Dict action space.
            action_topic: The single action topic to expose as a Box space.
        """
        super().__init__(env)
        self._action_topic = action_topic
        action_space = cast(_ActionSpaceWithTopics, env.action_space)
        self.action_space = action_space.spaces[action_topic]

    def step(self, action: ActionValue) -> tuple:
        """Map a single action value to topic-keyed dict and step the env.

        Args:
            action: Box action value for the wrapped action topic.

        Returns:
            The ``(obs, reward, terminated, truncated, info)`` tuple from
            the underlying env's ``step``.
        """
        return self.env.step({self._action_topic: action})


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
    # Validate configuration
    input_checks(config)

    # Copy config to avoid mutating the original
    config = dict(config)

    # Extract config values
    env_wrapper_config: dict[str, Any] = config.pop("env_wrapper_config")
    total_timesteps: int = int(config.pop("total_timesteps"))
    model_path: str = str(config.pop("model_save_path"))
    policy: str = str(config.pop("policy"))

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
        env = _SingleTopicActionEnv(env, action_topic)

    # Filter config to only include valid PPO kwargs
    ppo_kwargs = {k: v for k, v in config.items() if k in VALID_PPO_KWARGS}

    # Create model with filtered PPO kwargs
    try:
        model = PPO(policy=policy, env=env, **ppo_kwargs)
    except Exception as e:
        raise RuntimeError(
            f"Failed to create PPO model: {e}\n" f"PPO kwargs:\n{ppo_kwargs}"
        ) from e

    model_dir: str = os.path.dirname(model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    try:
        try:
            model.learn(total_timesteps=total_timesteps)
        except FlowGamesRunDoneError:
            # SB3 collects full n_steps rollout chunks, so the last chunk
            # can overrun the environment's episode budget; the run ending
            # mid-collection still leaves a model worth keeping.
            pass
        model.save(model_path)
    finally:
        env.close()

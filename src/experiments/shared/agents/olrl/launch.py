"""Fixed-horizon trajectory optimization for FlowGames experiments."""

import math
import signal
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import gymnasium as gym
import jax
import numpy as np
from gymnasium.wrappers import FlattenObservation
from pontryagin.main import optimize_trajectory
from pontryagin.sm import GymSystem
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env
from flowgames.environment.wrappers.utils import SingleTopicActionEnv


class CumulativeRewardEnv(gym.Wrapper):
    """Append cumulative reward to the flat observation."""

    def __init__(self, env: Any) -> None:
        """Initialize the cumulative reward state.

        Args:
            env: Environment with flat observations and continuous actions.
        """
        super().__init__(env)
        observation_space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.append(observation_space.low, -np.inf),
            high=np.append(observation_space.high, np.inf),
            dtype=np.float32,
        )
        self.total_reward = 0.0
        self.terminal_observation: np.ndarray | None = None

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        """Reset the reward state at each episode.

        Args:
            **kwargs: Keyword arguments forwarded to the environment reset.

        Returns:
            Initial observation with zero appended and reset info.
        """
        obs, info = self.env.reset(**kwargs)
        self.total_reward = 0.0
        self.terminal_observation = None
        return np.append(obs, self.total_reward).astype(np.float32), info

    def _augment_reward(self, reward: float) -> float:
        """Accumulate the current reward.

        Args:
            reward: Reward received at the current step.

        Returns:
            Cumulative episode reward.
        """
        self.total_reward += reward
        return self.total_reward

    def step(self, action: Any) -> tuple:
        """Clip actions and append the reward state.

        After episode termination, pad the remaining trajectory with the
        terminal observation and zero step reward.

        Args:
            action: Continuous action for the current step.

        Returns:
            Augmented observation, reward, termination flag, truncation flag,
            and step info.
        """
        if self.terminal_observation is not None:
            # Upstream expects a fixed-length trajectory even after termination.
            state = self.terminal_observation.copy()
            state[-1] = self._augment_reward(0.0)
            return state, 0.0, True, False, {}
        space = self.action_space
        assert isinstance(space, gym.spaces.Box), "OLRL requires Box actions"
        action = np.clip(np.asarray(action), space.low, space.high).astype(
            space.dtype
        )
        obs, reward, terminated, truncated, info = self.env.step(action)
        state = np.append(obs, self._augment_reward(float(reward))).astype(
            np.float32
        )
        if terminated or truncated:
            self.terminal_observation = state
        return state, reward, terminated, truncated, info


class InstantaneousRewardEnv(CumulativeRewardEnv):
    """Append the latest reward, including zero during padding."""

    def _augment_reward(self, reward: float) -> float:
        """Expose the current reward.

        Args:
            reward: Reward received at the current step.

        Returns:
            Current step reward.
        """
        return reward


class OLRLCumulativeRewardSystem(GymSystem):
    """Expose cumulative reward as the terminal objective."""

    def __init__(self, env: CumulativeRewardEnv) -> None:
        """Initialize the system state and dimensions.

        Args:
            env: Environment with a reward-augmented observation.
        """
        # Bypass the parent constructor because env is already instantiated.
        self.env = env
        self.copy_x = False
        self.x0 = self._reset()
        self.dx = len(self.x0)
        assert isinstance(
            env.action_space, gym.spaces.Box
        ), "OLRL requires Box actions"
        self.du = env.action_space.shape[0]

    def r(self, t: Any, x: Any, u: Any) -> float:
        """Return zero running reward.

        Args:
            t: Trajectory step (unused).
            x: Current system state (unused).
            u: Current action (unused).

        Returns:
            Zero, since the cumulative objective is evaluated at termination.
        """
        return 0.0

    # Match the optimizer's terminal objective method name.
    def rT(self, x: Any) -> Any:  # noqa: N802
        """Return the terminal objective.

        Args:
            x: Final system state with the appended reward coordinate.

        Returns:
            Final reward coordinate.
        """
        return x[-1]


class OLRLInstantaneousRewardSystem(OLRLCumulativeRewardSystem):
    """Sum the reward states from the running and terminal objectives."""

    def r(self, t: Any, x: Any, u: Any) -> Any:
        """Return the running objective.

        Args:
            t: Trajectory step (unused).
            x: Current system state with the appended reward coordinate.
            u: Current action (unused).

        Returns:
            Current reward coordinate.
        """
        return x[-1]


# Validate all settings before starting the physical environment.
def launch_olrl_agent(  # noqa: PLR0912
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run RLS trajectory optimization and save the trained trajectory.

    Args:
        config: Environment configuration, trajectory optimizer settings,
            and model_save_path for the NumPy trajectory artifact.
        agents_config: Agent definitions for the experiment.
        network_config: Network configuration for the experiment.

    Raises:
        ValueError: If the action configuration does not specify exactly one
            continuous topic, the reward augmentation is unsupported, or an
            optimizer parameter is invalid.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    env_config = config["env_wrapper_config"]
    action_descriptions = env_config["action_descriptions"]
    if len(action_descriptions) != 1:
        raise ValueError("OLRL requires one continuous action topic.")
    topic = next(iter(action_descriptions))
    if action_descriptions[topic]["type"] != "continuous":
        raise ValueError("OLRL requires continuous actions.")

    reward_augmentation = config.get("reward_augmentation", "instantaneous")
    if reward_augmentation not in ("instantaneous", "cumulative"):
        raise ValueError(f"Unknown reward augmentation: {reward_augmentation}")

    horizon, initial_std = config["u0"]
    for name, value in (("steps", config["steps"]), ("horizon", horizon)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer; got {value!r}."
            )

    for name, value in (
        ("initial_std", initial_std),
        ("lr", config["lr"]),
        ("std", config["std"]),
        ("s0", config["s0"]),
        ("alpha", config["alpha"]),
    ):
        if not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite; got {value!r}.")

    for name, value in (
        ("initial_std", initial_std),
        ("lr", config["lr"]),
        ("std", config["std"]),
    ):
        if value < 0:
            raise ValueError(f"{name} must be nonnegative; got {value!r}.")
    if config["s0"] <= 0:
        raise ValueError(f"s0 must be positive; got {config['s0']!r}.")
    if not 0 <= config["alpha"] <= 1:
        raise ValueError(f"alpha must be in [0, 1]; got {config['alpha']!r}.")

    base_env = make_env(env_config, agents_config, network_config)
    try:
        env = SingleTopicActionEnv(FlattenObservation(base_env), topic)
        if reward_augmentation == "instantaneous":
            system = OLRLInstantaneousRewardSystem(InstantaneousRewardEnv(env))
        else:
            system = OLRLCumulativeRewardSystem(CumulativeRewardEnv(env))
        keys = jax.random.split(jax.random.PRNGKey(config["seed"]), 5)
        u0 = initial_std * jax.random.normal(keys[0], (horizon, system.du))
        trajectory, _, _ = optimize_trajectory(
            u0,
            system,
            keys[3],
            method="rls",
            steps=config["steps"],
            monitor=None,
            plot=False,
            lr=config["lr"],
            std=float(config["std"]),
            s0=config["s0"],
            alpha=config["alpha"],
        )
        model_path = Path(config["model_save_path"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(model_path, np.asarray(trajectory), allow_pickle=False)
        base_env.finish_run()
    except FlowGamesRunDoneError:
        pass
    finally:
        base_env.close()

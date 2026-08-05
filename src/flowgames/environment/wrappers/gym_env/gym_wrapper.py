"""Wrapper for FlowGamesEnvironment agents using Gym interface.

Example action configuration (from YAML perspective):

action:
  propeller_speeds:
    type: discrete
    size: 3
    n_actions: 5

  steering:
    type: continuous
    size: 1

  expert_selector:
    type: moe
    n_agents: 4

This results in the following Gym action space:

gym.spaces.Dict({
    "propeller_speeds": MultiDiscrete([11, 11, 11]),  # quantized values in [-1,
    1]
    "steering": Box(-1, 1, shape=(1,), dtype=float32),
    "expert_selector": Discrete(5),                   # MoE routing
})

At each step(), the agent provides a dictionary matching the action space,
which is then encoded into a FlowGamesAction and sent via RPC.
"""

from collections.abc import Callable
from typing import Any

import gym
import gym.spaces
import numpy as np

from flowgames.environment.wrappers.base_wrapper import FlowGamesWrapperBase
from flowgames.types import ActionValue


class FlowGamesGymEnv(FlowGamesWrapperBase, gym.Env):
    """Gym environment wrapper for FlowGamesEnvironment agents."""

    def _create_action_space(
        self, action_descs: dict[str, dict[str, Any]]
    ) -> tuple[
        gym.spaces.Dict, dict[str, Callable[[Any], dict[str, ActionValue]]]
    ]:
        """Create gym.spaces action space and encoders."""
        spaces: dict[str, gym.spaces.Space] = {}
        encoders: dict[str, Callable[[Any], dict[str, ActionValue]]] = {}

        for topic, desc in action_descs.items():
            # Copy before adding 'topic' so the caller's descriptor is
            # left untouched.
            desc = dict(desc)  # noqa: PLW2901
            desc["topic"] = topic
            space, encoder = self._define_action_space_and_encoder(
                desc, gym.spaces
            )
            spaces[topic] = space
            encoders[topic] = encoder

        return gym.spaces.Dict(spaces), encoders

    def _create_observation_space(self) -> gym.spaces.Dict:
        """Create gym.spaces observation space."""
        return gym.spaces.Dict(
            {
                topic: gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=shape, dtype=np.float32
                )
                for topic, shape in self._obs_shapes.items()
            }
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation."""
        super().reset(seed=seed)
        new_observation = self._perform_reset()
        return new_observation, {}

    def step(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, raw_action: dict[str, Any]
    ) -> tuple[dict, float, bool, dict]:
        """Perform an action and return the result as a gym 4-tuple.

        The dict-keyed action and 4-tuple return intentionally differ from
        ``gym.Env.step``'s generic signature; this wrapper adapts FlowGames's
        action interface to gym.
        """
        new_observation, new_reward, done = self._perform_step(raw_action)
        info = {}

        return new_observation, new_reward, done, info

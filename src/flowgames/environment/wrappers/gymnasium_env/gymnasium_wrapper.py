"""Wrapper for FlowGamesEnvironment agents using Gymnasium interface."""

from collections.abc import Callable
from typing import Any

import gymnasium
import numpy as np

from flowgames.environment.wrappers.base_wrapper import FlowGamesWrapperBase
from flowgames.types import ActionValue


class FlowGamesGymnasiumEnv(FlowGamesWrapperBase, gymnasium.Env):
    """Gymnasium environment wrapper for FlowGamesEnvironment agents."""

    def _create_action_space(
        self, action_descs: dict[str, dict[str, Any]]
    ) -> tuple[
        gymnasium.spaces.Dict,
        dict[str, Callable[[Any], dict[str, ActionValue]]],
    ]:
        """Create gymnasium.spaces action space and encoders."""
        spaces: dict[str, gymnasium.spaces.Space] = {}
        encoders: dict[str, Callable[[Any], dict[str, ActionValue]]] = {}

        for topic, desc in action_descs.items():
            # Copy before adding 'topic' so the caller's descriptor is
            # left untouched.
            desc = dict(desc)  # noqa: PLW2901
            desc["topic"] = topic
            space, encoder = self._define_action_space_and_encoder(
                desc, gymnasium.spaces
            )
            spaces[topic] = space
            encoders[topic] = encoder

        return gymnasium.spaces.Dict(spaces), encoders

    def _create_observation_space(self) -> gymnasium.spaces.Dict:
        """Create gymnasium.spaces observation space."""
        return gymnasium.spaces.Dict(
            {
                topic: gymnasium.spaces.Box(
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
    ) -> tuple[dict, float, bool, bool, dict]:
        """Perform an action and return the result as a gymnasium 5-tuple.

        The dict-keyed action differs from the generic ``gymnasium.Env.step``
        signature; this wrapper adapts FlowGames's action interface.
        """
        new_observation, new_reward, done = self._perform_step(raw_action)
        terminated = done
        truncated = False
        info = {}

        return new_observation, new_reward, terminated, truncated, info

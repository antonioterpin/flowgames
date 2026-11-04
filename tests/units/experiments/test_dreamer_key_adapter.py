"""Tests for FlowGames-to-Dreamer dictionary key translation."""

from __future__ import annotations

import re
from typing import Any, cast

import gym
import numpy as np
import pytest
from embodied.envs.from_gym import FromGym
from gym import spaces

from experiments.shared.agents.dreamer.key_adapter import (
    DreamerKeyAdapter,
)


def _keys(space: Any) -> set[str]:
    """Return the keys of a Gym ``Dict`` space.

    Args:
        space: A ``gym.spaces.Dict`` (typed as the generic ``Space`` by gym).

    Returns:
        The space's key set.
    """
    return set(space.spaces)


class _FakeFlowGamesEnv(gym.Env):
    """Minimal dictionary Gym environment using dotted FlowGames topic keys."""

    observation_space = gym.spaces.Dict(  # type: ignore
        {
            "agent.previous_action": gym.spaces.Box(-1, 1, (1,), np.float32),  # type: ignore
            "cylinder.speed": gym.spaces.Box(-1, 1, (1,), np.float32),  # type: ignore
            "torque.filtered": gym.spaces.Box(-1, 1, (1,), np.float32),  # type: ignore
        }
    )
    action_space = gym.spaces.Dict(  # type: ignore
        {
            "cylinder.speed_command": gym.spaces.Box(  # type: ignore
                -1, 1, (1,), np.float32
            )
        }
    )

    def __init__(self) -> None:
        """Initialize action capture for boundary assertions.

        Args:
            None.

        Returns:
            None.
        """
        self.received_action: dict[str, Any] | None = None

    def _observation(self) -> dict[str, np.ndarray]:
        """Return one zero-valued observation in the original key namespace.

        Args:
            None.

        Returns:
            An observation keyed by original FlowGames topic names.
        """
        return {
            key: np.zeros(space.shape, space.dtype)
            for key, space in self.observation_space.spaces.items()  # type: ignore
        }

    def reset(self, **kwargs: Any) -> tuple[dict[str, np.ndarray], dict]:
        """Return an initial observation using original FlowGames keys.

        Args:
            **kwargs: Unused Gym reset options.

        Returns:
            The initial observation and an empty info dictionary.
        """
        del kwargs
        return self._observation(), {}

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict, float, bool, bool, dict]:
        """Record the action received below the Dreamer adapter boundary.

        Args:
            action: Action dictionary passed to the raw environment.

        Returns:
            A Gym step tuple containing the next observation.
        """
        self.received_action = action
        return self._observation(), 0.0, False, False, {}


def _dict_env(*, observations: list[str], actions: list[str]) -> gym.Env:
    """Create a fake environment with caller-selected dictionary keys.

    Args:
        observations: Observation-space keys to expose.
        actions: Action-space keys to expose.

    Returns:
        A fake Gym environment with the requested spaces.
    """
    env = _FakeFlowGamesEnv()
    box = gym.spaces.Box(-1, 1, (1,), np.float32)  # type: ignore
    env.observation_space = gym.spaces.Dict({key: box for key in observations})  # type: ignore
    env.action_space = gym.spaces.Dict({key: box for key in actions})  # type: ignore
    return env


def test_adapter_translates_spaces_observations_and_actions() -> None:
    """Keep dotted topics below the adapter without changing array objects.

    Args:
        None.

    Returns:
        None.
    """
    raw = _FakeFlowGamesEnv()
    env = DreamerKeyAdapter(raw)

    assert _keys(env.observation_space) == {
        "agent_previous_action",
        "cylinder_speed",
        "torque_filtered",
    }, "Dreamer observation-space keys must be sanitized"
    assert _keys(env.action_space) == {
        "cylinder_speed_command"
    }, "Dreamer action-space keys must be sanitized"

    reset_observation, _ = env.reset()
    assert set(reset_observation) == _keys(
        env.observation_space
    ), "Reset observations must use the sanitized observation-space keys"
    action = np.array([0.25], dtype=np.float32)
    step_observation, *_ = env.step({"cylinder_speed_command": action})
    assert set(step_observation) == _keys(
        env.observation_space
    ), "Step observations must use the sanitized observation-space keys"
    assert (
        raw.received_action is not None
    ), "The wrapped environment must receive the Dreamer action"
    assert set(raw.received_action) == {
        "cylinder.speed_command"
    }, "Dreamer actions must be reverse-mapped to the original FlowGames key"
    assert (
        raw.received_action["cylinder.speed_command"] is action
    ), "Action values must cross the adapter without copying"
    assert all(
        "." not in key for key in reset_observation
    ), "Dotted observation keys must not cross the Dreamer boundary"
    assert all(
        "." not in key for key in _keys(env.action_space)
    ), "Dotted action keys must not cross the Dreamer boundary"


@pytest.mark.parametrize("namespace", ["observation", "action"])
def test_adapter_rejects_sanitized_key_collisions(namespace: str) -> None:
    """Reject ambiguous mappings independently in each key namespace.

    Args:
        namespace: Dictionary namespace selected by pytest parametrization.

    Returns:
        None.
    """
    kwargs = {
        "observations": ["ok"],
        "actions": ["ok_action"],
    }
    kwargs[f"{namespace}s"] = ["a.b", "a_b"]
    with pytest.raises(ValueError, match=rf"Dreamer {namespace} key collision"):
        DreamerKeyAdapter(_dict_env(**kwargs))


@pytest.mark.parametrize(
    ("observations", "actions", "reserved"),
    [
        (["reward"], ["action"], "reward"),
        (["is.first"], ["action"], "is_first"),
        (["consec"], ["action"], "consec"),
        (["observation"], ["reset"], "reset"),
    ],
)
def test_adapter_rejects_reserved_keys(
    observations: list[str], actions: list[str], reserved: str
) -> None:
    """Prevent source keys from shadowing Dreamer's synthetic dictionary keys.

    Args:
        observations: Raw observation keys selected by parametrization.
        actions: Raw action keys selected by parametrization.
        reserved: Expected reserved Dreamer key in the error message.

    Returns:
        None.
    """
    with pytest.raises(ValueError, match=rf"reserved key '{reserved}'"):
        DreamerKeyAdapter(_dict_env(observations=observations, actions=actions))


def test_from_gym_exposes_only_ninjax_safe_keys() -> None:
    """Expose identifier-safe keys after Dreamer's generic Gym wrapper.

    Args:
        None.

    Returns:
        None.
    """
    env = FromGym(DreamerKeyAdapter(_FakeFlowGamesEnv()))
    valid_name = re.compile(r"^[A-Za-z0-9_]+$")

    assert all(
        valid_name.fullmatch(key) for key in env.obs_space
    ), "FromGym observation keys must satisfy Ninjax module-name rules"
    assert all(
        valid_name.fullmatch(key) for key in env.act_space
    ), "FromGym action keys must satisfy Ninjax module-name rules"


@pytest.mark.parametrize(
    "splits",
    [
        {"packet": {"kept": (1,)}},
        {"packet": {"part": (1,)}, "other": {"part": (1,)}},
        {"packet": {"other": (1,)}, "other": {"part": (1,)}},
    ],
)
def test_split_observations_cannot_overwrite_inputs(splits) -> None:
    """Splitting a packet must never silently replace another input."""
    raw = _dict_env(
        observations=["packet", "other", "kept"], actions=["action"]
    )
    with pytest.raises(ValueError, match="collision"):
        DreamerKeyAdapter(raw, split_observation_keys=splits)


def test_split_observation_preserves_bounds() -> None:
    """Split parts retain the source bounds and values in packing order."""
    raw = _dict_env(observations=["packet"], actions=["action"])
    raw.observation_space = spaces.Dict(
        {
            "packet": spaces.Box(
                np.array([-2, 0], np.float32),
                np.array([2, 1], np.float32),
            )
        }
    )
    env = DreamerKeyAdapter(
        raw, split_observation_keys={"packet": {"left": (1,), "right": (1,)}}
    )
    observation_space = cast(spaces.Dict, env.observation_space)
    np.testing.assert_array_equal(
        cast(spaces.Box, observation_space["left"]).low, [-2]
    )
    np.testing.assert_array_equal(
        cast(spaces.Box, observation_space["right"]).high, [1]
    )
    observation = env._sanitize_observation({"packet": np.array([1, 0.5])})
    np.testing.assert_array_equal(observation["right"], [0.5])
    with pytest.raises(ValueError, match="values"):
        env._sanitize_observation({"packet": np.array([1, 0.5, 4])})

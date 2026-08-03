"""Tests for FlowGamesGymEnv wrapper with monkeypatched RPC.

Verifies the API contract between the Gym wrapper and the RPC layer:
initialization exposes valid action space, reset/step return correct
shapes, done flag propagates, and close forwards to client.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gym
import gym.spaces
import numpy as np
import pytest

from flowgames.environment.wrappers.gym_env import FlowGamesGymEnv


class DummyFuture:
    """Dummy Future mimicking portal.client.Future."""

    def __init__(self, value: Any):
        """Initialize with a value to return on result()."""
        self._value = value

    def result(self, timeout: float | None = None) -> Any:
        """Return the stored value immediately."""
        return self._value


class DummyClient:
    """Dummy portal.Client replacement for tests."""

    def __init__(self, obs_sequence: list[dict[str, Any]]):
        """Initialize with a sequence of observations to return."""
        self._obs_iter = iter(obs_sequence)
        self.closed = False

    def connect(self, timeout: float) -> bool:
        """Pretend connection always succeeds."""
        return True

    def perform_action(self, action: dict[str, Any]) -> DummyFuture:
        """Accept any action and return success."""
        return DummyFuture(True)

    def get_obs(self, agent_id: str) -> DummyFuture:
        """Return the next observation in the sequence."""
        try:
            return DummyFuture(next(self._obs_iter))
        except StopIteration:
            raise RuntimeError("No more observations available")

    def close(self, timeout: float) -> None:
        """Mark the client as closed."""
        self.closed = True


@pytest.fixture
def action_descriptions() -> dict[str, dict[str, Any]]:
    """Valid mixed action description."""
    return {
        "propeller_speeds": {
            "type": "discrete",
            "size": 3,
            "n_actions": 2,
        },
        "steering": {"type": "continuous", "size": 1},
        "expert_selector": {"type": "moe", "n_agents": 2},
    }


@pytest.fixture
def obs_shapes() -> dict[str, tuple[int, ...]]:
    """Valid observation shape dictionary."""
    return {"velocity": (2,), "pressure": (1,)}


@pytest.fixture
def make_ready_feedback() -> Callable[[], dict[str, Any]]:
    """Factory producing fresh ready FlowGamesFeedback dictionaries.

    The wrapper mutates feedback observations in place, so each call
    returns a brand-new deep structure: sharing one dict between reset()
    and step() would silently change which branch step() exercises.
    """

    def _make() -> dict[str, Any]:
        return {
            "ready": True,
            "observation": {
                "velocity": np.array([1.0, 2.0], dtype=np.float32),
                "pressure": 0.5,
            },
            "reward": 1.0,
            "episode_done": False,
            "run_done": False,
        }

    return _make


@pytest.fixture
def done_feedback() -> dict[str, Any]:
    """A terminal FlowGamesFeedback dictionary."""
    return {
        "ready": True,
        "observation": {
            "velocity": np.array([0.0, 0.0], dtype=np.float32),
            "pressure": 0.0,
        },
        "reward": 0.0,
        "episode_done": True,
        "run_done": False,
    }


@pytest.fixture
def monkeypatched_env(
    monkeypatch: pytest.MonkeyPatch,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> FlowGamesGymEnv:
    """FlowGamesGymEnv with RPC fully monkeypatched."""
    dummy_client = DummyClient(obs_sequence=[make_ready_feedback()])

    monkeypatch.setattr(
        "flowgames.environment.wrappers.base_wrapper.portal.Client",
        lambda *args, **kwargs: dummy_client,
    )

    return FlowGamesGymEnv(
        agent_id="agent_0",
        rpc_host="localhost",
        rpc_port=5000,
        action_descriptions=action_descriptions,
        obs_shapes=obs_shapes,
        obs_polling_freq=100.0,
    )


def test_env_initialization(monkeypatched_env: FlowGamesGymEnv) -> None:
    """Environment initializes and exposes a valid action space."""
    assert isinstance(
        monkeypatched_env.action_space, gym.spaces.Dict
    ), "Action space should be a gym.spaces.Dict"
    sample = monkeypatched_env.action_space.sample()
    assert monkeypatched_env.action_space.contains(
        sample
    ), "Sampled action should be valid"


def test_reset_returns_valid_observation(
    monkeypatched_env: FlowGamesGymEnv,
) -> None:
    """reset() returns observation matching configured obs_shapes."""
    obs, info = monkeypatched_env.reset()

    assert isinstance(obs, dict), "Observation should be a dictionary"
    assert "velocity" in obs
    assert obs["velocity"].shape == (2,)
    assert obs["pressure"].shape == (1,)
    assert info == {}


def test_step_accepts_valid_action(
    monkeypatch: pytest.MonkeyPatch,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """step() accepts a valid structured action and returns expected types."""
    dummy_client = DummyClient(
        obs_sequence=[make_ready_feedback(), make_ready_feedback()]
    )
    monkeypatch.setattr(
        "flowgames.environment.wrappers.base_wrapper.portal.Client",
        lambda *args, **kwargs: dummy_client,
    )

    env = FlowGamesGymEnv(
        agent_id="agent_0",
        rpc_host="localhost",
        rpc_port=5000,
        action_descriptions=action_descriptions,
        obs_shapes=obs_shapes,
        obs_polling_freq=100.0,
    )
    env.reset()

    action = {
        "propeller_speeds": np.array([1, 2, 0], dtype=np.int64),
        "steering": np.array([0.0], dtype=np.float32),
        "expert_selector": 1,
    }
    obs, reward, done, info = env.step(action)

    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert done is False
    assert info == {}


def test_step_propagates_done_flag(
    monkeypatch: pytest.MonkeyPatch,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
    done_feedback: dict[str, Any],
) -> None:
    """episode_done in feedback propagates to done=True."""
    dummy_client = DummyClient(
        obs_sequence=[make_ready_feedback(), done_feedback]
    )
    monkeypatch.setattr(
        "flowgames.environment.wrappers.base_wrapper.portal.Client",
        lambda *args, **kwargs: dummy_client,
    )

    env = FlowGamesGymEnv(
        agent_id="agent_0",
        rpc_host="localhost",
        rpc_port=5000,
        action_descriptions=action_descriptions,
        obs_shapes=obs_shapes,
        obs_polling_freq=100.0,
    )
    env.reset()

    _, _, done, _ = env.step(env.action_space.sample())
    assert done is True


def test_close_closes_rpc_client(
    monkeypatched_env: FlowGamesGymEnv,
) -> None:
    """close() forwards to the RPC client."""
    client = monkeypatched_env._client
    monkeypatched_env.close()
    assert client.closed is True

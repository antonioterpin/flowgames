"""Check Gym and Gymnasium wrappers through a stub RPC client.

Shared behavior is parametrized over both wrappers. API-specific tests
check their four- and five-element step results.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple
from unittest.mock import MagicMock

import gym
import gym.spaces
import gymnasium
import gymnasium.spaces
import numpy as np
import pytest

from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.types import FlowGamesCmd, FlowGamesFeedback
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gym_env import FlowGamesGymEnv
from flowgames.environment.wrappers.gym_env.make_gym import (
    make_env as make_gym_env,
)
from flowgames.environment.wrappers.gymnasium_env import FlowGamesGymnasiumEnv
from flowgames.environment.wrappers.gymnasium_env.make_gymnasium import (
    make_env as make_gymnasium_env,
)
from flowgames.environment.wrappers.utils import SingleTopicActionEnv
from flowgames.types import PHASE_CLOCK_OBS_KEY
from tests.support.fake_portal import FakeFuture, FakePortalClient

_CLIENT = "flowgames.environment.wrappers.base_wrapper.portal.Client"


class WrapperSpec(NamedTuple):
    """One wrapper flavor under test."""

    env_cls: type[Any]
    spaces: Any
    make_env: Callable[..., Any]
    step_arity: int


_SPECS = [
    WrapperSpec(FlowGamesGymEnv, gym.spaces, make_gym_env, 4),
    WrapperSpec(FlowGamesGymnasiumEnv, gymnasium.spaces, make_gymnasium_env, 5),
]


def _unpack_step(
    result: tuple[Any, ...], spec: WrapperSpec
) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
    """Normalize a step return to ``(obs, reward, done, info)``.

    Args:
        result: Whatever the wrapper's ``step`` returned.
        spec: The wrapper flavor that produced it.

    Returns:
        The four fields both APIs share, with Gymnasium's ``terminated``
        standing in for ``done``.
    """
    assert len(result) == spec.step_arity, (
        f"{spec.env_cls.__name__}.step must return a "
        f"{spec.step_arity}-tuple, got {len(result)} elements"
    )
    if spec.step_arity == 4:
        obs, reward, done, info = result
        return obs, reward, done, info
    obs, reward, terminated, _truncated, info = result
    return obs, reward, terminated, info


@pytest.fixture(params=_SPECS, ids=["gym", "gymnasium"])
def spec(request: pytest.FixtureRequest) -> WrapperSpec:
    """The wrapper flavor under test."""
    return request.param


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
            "complete": True,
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
        "complete": True,
        "observation": {
            "velocity": np.array([0.0, 0.0], dtype=np.float32),
            "pressure": 0.0,
        },
        "reward": 0.0,
        "episode_done": True,
        "run_done": False,
    }


@pytest.fixture
def build_env(
    monkeypatch: pytest.MonkeyPatch,
    spec: WrapperSpec,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
) -> Callable[[list[dict[str, Any]]], Any]:
    """Factory building the wrapper under test over a scripted RPC client."""

    def _build(feedbacks: list[dict[str, Any]]) -> Any:
        client = FakePortalClient(feedbacks)
        monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
        return spec.env_cls(
            agent_id="agent_0",
            rpc_host="localhost",
            rpc_port=5000,
            action_descriptions=action_descriptions,
            obs_shapes=obs_shapes,
            obs_polling_freq=100.0,
        )

    return _build


@pytest.fixture
def monkeypatched_env(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> Any:
    """The wrapper under test with RPC fully monkeypatched."""
    return build_env([make_ready_feedback()])


def test_env_initialization(monkeypatched_env: Any, spec: WrapperSpec) -> None:
    """A discrete action description maps to the documented quantized space.

    The ``propeller_speeds`` description (``n_actions=2``, ``size=3``) must
    yield a ``MultiDiscrete`` space with ``2 * n_actions + 1`` choices per
    component, and the encoder must map index vectors onto the uniform
    quantization grid over [-1, 1] under the action's topic key.
    """
    assert isinstance(
        monkeypatched_env.action_space, spec.spaces.Dict
    ), f"Action space should be a {spec.spaces.__name__}.Dict"

    # Pinned to the action_descriptions fixture: n_actions=2, size=3.
    n_actions = 2
    size = 3
    n_choices = 2 * n_actions + 1
    space = monkeypatched_env.action_space["propeller_speeds"]
    assert isinstance(space, spec.spaces.MultiDiscrete), (
        "A 'discrete' action description must map to a MultiDiscrete "
        f"space, got {type(space).__name__}"
    )
    assert space.nvec.tolist() == [n_choices] * size, (
        f"Each of the {size} components must offer 2 * n_actions + 1 = "
        f"{n_choices} quantized choices, got nvec={space.nvec.tolist()}"
    )

    # The encoder maps indices [0, 1, n_choices - 1] onto the uniform grid
    # linspace(-1, 1, n_choices) = [-1, -0.5, 0, 0.5, 1] under the topic key.
    encoder = monkeypatched_env._action_encoders["propeller_speeds"]
    encoded = encoder(np.array([0, 1, n_choices - 1], dtype=np.int64))
    assert set(encoded) == {"propeller_speeds"}, (
        "The discrete encoder must emit values under the action's topic "
        f"key, got keys {sorted(encoded)}"
    )
    np.testing.assert_allclose(
        np.asarray(encoded["propeller_speeds"], dtype=np.float32),
        np.array([-1.0, -0.5, 1.0], dtype=np.float32),
        err_msg=(
            "Discrete indices must map to the uniform quantization grid "
            "linspace(-1, 1, 2 * n_actions + 1)"
        ),
    )


def test_continuous_and_moe_descriptions_map_to_their_spaces(
    monkeypatched_env: Any, spec: WrapperSpec
) -> None:
    """A continuous description yields a Box, a moe one a Discrete.

    The moe space carries one extra choice beyond ``n_agents`` (the
    fixture's ``n_agents=2`` gives three), and its encoder must emit a
    plain ``int`` because the payload crosses the RPC boundary.
    """
    steering = monkeypatched_env.action_space["steering"]
    assert isinstance(steering, spec.spaces.Box), (
        "A 'continuous' action description must map to a Box space, got "
        f"{type(steering).__name__}"
    )
    assert steering.shape == (
        1,
    ), f"The Box shape must follow the description's size, got {steering.shape}"
    assert steering.dtype == np.float32, (
        "A continuous description must yield a float32 Box, got"
        f" {steering.dtype}"
    )

    selector = monkeypatched_env.action_space["expert_selector"]
    assert isinstance(selector, spec.spaces.Discrete), (
        "A 'moe' action description must map to a Discrete space, got "
        f"{type(selector).__name__}"
    )
    assert int(selector.n) == 3, (
        "The moe space must offer n_agents + 1 = 3 choices, got "
        f"{int(selector.n)}"
    )

    encoded = monkeypatched_env._action_encoders["expert_selector"](np.int64(2))
    assert encoded == {
        "expert_selector": 2
    }, f"A moe description must encode to its expert index, got {encoded}"
    assert isinstance(encoded["expert_selector"], int), (
        "The moe encoder must emit a plain int, got "
        f"{type(encoded['expert_selector']).__name__}"
    )


def test_observation_space_mirrors_obs_shapes(
    monkeypatched_env: Any,
    spec: WrapperSpec,
    obs_shapes: dict[str, tuple[int, ...]],
) -> None:
    """Each configured obs topic becomes an unbounded float32 Box."""
    assert isinstance(
        monkeypatched_env.observation_space, spec.spaces.Dict
    ), f"Observation space should be a {spec.spaces.__name__}.Dict"
    assert set(monkeypatched_env.observation_space.spaces) == set(obs_shapes), (
        "Every configured obs topic must appear in the space, got"
        f" {monkeypatched_env.observation_space.spaces}"
    )

    for topic, shape in obs_shapes.items():
        box = monkeypatched_env.observation_space[topic]
        assert isinstance(
            box, spec.spaces.Box
        ), f"Obs topic '{topic}' must map to a Box, got {type(box).__name__}"
        assert box.shape == shape, (
            f"Obs topic '{topic}' must keep its configured shape {shape}, "
            f"got {box.shape}"
        )
        assert (
            box.dtype == np.float32
        ), f"Each obs Box must be float32, got {box.dtype}"
        assert np.all(
            np.isneginf(box.low)
        ), f"Obs topic '{topic}' must be unbounded below, got {box.low}"
        assert np.all(
            np.isposinf(box.high)
        ), f"Obs topic '{topic}' must be unbounded above, got {box.high}"


def test_unknown_action_type_is_rejected(
    monkeypatched_env: Any, spec: WrapperSpec
) -> None:
    """The space builder refuses an action type outside the three known kinds.

    ``input_checks_env`` rejects such a description before construction
    reaches here, so the builder is exercised directly to pin the two
    layers to the same set of types.
    """
    with pytest.raises(ValueError, match="Unknown action type"):
        monkeypatched_env._define_action_space_and_encoder(
            {"topic": "steering", "type": "bogus", "size": 1}, spec.spaces
        )


def test_reset_returns_valid_observation(monkeypatched_env: Any) -> None:
    """reset() returns observation matching configured obs_shapes."""
    obs, info = monkeypatched_env.reset()

    assert isinstance(obs, dict), "Observation should be a dictionary"
    assert (
        "velocity" in obs
    ), f"Every configured obs key must be present, got {obs.keys()}"
    assert obs["velocity"].shape == (
        2,
    ), f"velocity must follow its configured shape, got {obs['velocity'].shape}"
    assert obs["pressure"].shape == (
        1,
    ), f"pressure must follow its configured shape, got {obs['pressure'].shape}"
    assert info == {
        "reward": 1.0,
        "episode_started_s": None,
        "episode_elapsed_s": None,
    }, "Expose the initial sample reward and episode origin"


def test_reset_accepts_a_seed(monkeypatched_env: Any) -> None:
    """reset(seed=...) seeds the underlying Env without altering the return.

    Both wrappers forward the seed to their library's ``Env.reset`` before
    polling, which is what populates ``np_random``.
    """
    obs, info = monkeypatched_env.reset(seed=1234)

    assert (
        monkeypatched_env.np_random is not None
    ), "reset(seed=...) must seed the underlying Env."
    assert set(obs) == {
        "velocity",
        "pressure",
    }, f"Seeding must not alter what reset returns, got {set(obs)}"
    assert info == {
        "reward": 1.0,
        "episode_started_s": None,
        "episode_elapsed_s": None,
    }, "Expose the initial sample reward and episode origin"


def test_environment_timing_reaches_reset_and_step(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
    spec: WrapperSpec,
) -> None:
    """Both wrappers preserve environment timing through terminal repeats."""
    first, second = make_ready_feedback(), make_ready_feedback()
    first.update(episode_started_s=100.0, episode_elapsed_s=0.2)
    second.update(episode_started_s=100.0, episode_elapsed_s=1.4)
    terminal = {**second, "ready": False, "episode_done": True}
    env = build_env([first, second, terminal])
    _, initial = env.reset()
    assert initial["episode_elapsed_s"] == 0.2, "Keep reset delivery timing"
    action = {
        "propeller_speeds": np.array([1, 2, 0], dtype=np.int64),
        "steering": np.array([0.0], dtype=np.float32),
        "expert_selector": 1,
    }
    _, _, _, measured = _unpack_step(env.step(action), spec)
    _, _, done, repeated = _unpack_step(env.step(action), spec)
    assert measured == {
        "episode_started_s": 100.0,
        "episode_elapsed_s": 1.4,
    }, "Keep the environment's clock rather than timing client polls"
    assert done, "The terminal delivery ends the episode"
    assert repeated == measured, "Terminal repeats keep sample timing"


def test_step_accepts_valid_action(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
    spec: WrapperSpec,
) -> None:
    """step() accepts a valid structured action and returns expected types."""
    env = build_env([make_ready_feedback(), make_ready_feedback()])
    env.reset()

    action = {
        "propeller_speeds": np.array([1, 2, 0], dtype=np.int64),
        "steering": np.array([0.0], dtype=np.float32),
        "expert_selector": 1,
    }
    obs, reward, done, info = _unpack_step(env.step(action), spec)

    assert isinstance(
        obs, dict
    ), f"step() must return the obs dict, got {type(obs)}"
    assert isinstance(
        reward, float
    ), f"step() must return a float reward, got {type(reward)}"
    assert (
        done is False
    ), "A step without episode_done must not end the episode."
    assert info == {}, f"step() carries no info in these wrappers, got {info}"


@pytest.mark.parametrize("readiness", ["complete", "partial", "blocked"])
def test_rejected_action_cannot_complete_a_step(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
    readiness: str,
) -> None:
    """A rejection raises even when a complete cached observation is ready."""
    feedback = make_ready_feedback()
    feedback.update(
        ready=readiness != "blocked", complete=readiness == "complete"
    )
    env = build_env([make_ready_feedback(), feedback])
    initial, _ = env.reset()
    env._perform_action = lambda _: FakeFuture(False)

    with pytest.raises(RuntimeError, match=r"Action rejected.*agent_0"):
        env.step(env.action_space.sample())

    assert (
        env._last_observation is initial
    ), "A rejection must preserve the prior observation"
    assert env._client.calls == [
        "get_obs",
        "get_obs",
    ], "Check lifecycle once, then fail promptly"


@pytest.mark.parametrize("done_flag", ["episode_done", "run_done"])
def test_action_rejected_at_episode_end_returns_terminal_feedback(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
    spec: WrapperSpec,
    done_flag: str,
) -> None:
    """Lifecycle cancellation still completes the normal terminal handshake."""
    env = build_env(
        [
            make_ready_feedback(),
            {
                "ready": False,
                "complete": False,
                "observation": None,
                "reward": None,
                done_flag: True,
            },
        ]
    )
    initial, _ = env.reset()
    env._perform_action = lambda _: FakeFuture(False)

    observation, reward, done, _ = _unpack_step(
        env.step(env.action_space.sample()), spec
    )

    assert done, "An episode boundary must be returned as terminal"
    assert (
        observation is initial
    ), "Terminal feedback carries the last observation"
    assert reward == 1.0, "Terminal feedback carries the last reward"

    env._client.finish_run = MagicMock(return_value=FakeFuture(None))
    env._get_obs = MagicMock(
        return_value=FakeFuture(
            FlowGamesFeedback(
                observation=None, reward=None, ready=False, run_done=True
            ).to_dict()
        )
    )
    env.finish_run()

    expected_calls = 0 if done_flag == "run_done" else 1
    assert (
        env._client.finish_run.call_count == expected_calls
    ), "Cleanup contacts the server only when the run has not already ended"
    assert (
        env._get_obs.call_count == expected_calls
    ), "An acknowledged shutdown needs no further observation RPC"


def test_step_forwards_the_encoded_action_over_rpc(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """The action reaching the RPC layer is encoded, not the raw indices.

    Index 4 is the top of the ``propeller_speeds`` quantization grid, so
    the payload must carry 1.0 rather than the index itself, tagged with
    the wrapper's agent id.
    """
    env = build_env([make_ready_feedback(), make_ready_feedback()])
    env.reset()

    env.step(
        {
            "propeller_speeds": np.array([4, 4, 4], dtype=np.int64),
            "steering": np.array([0.25], dtype=np.float32),
            "expert_selector": 2,
        }
    )

    (sent,) = env._client.actions
    assert (
        sent["agent_id"] == "agent_0"
    ), f"The action must be attributed to its agent, got {sent['agent_id']}"
    np.testing.assert_allclose(
        np.asarray(sent["actions"]["propeller_speeds"], dtype=np.float32),
        np.ones(3, dtype=np.float32),
        err_msg="Discrete indices must be encoded before leaving the wrapper",
    )
    assert sent["actions"]["expert_selector"] == 2, (
        "The RPC layer must receive the encoded action, not the raw index, got"
        f" {sent['actions']}"
    )


@pytest.mark.parametrize("spec", [_SPECS[1]], indirect=True)
@pytest.mark.parametrize(
    "action_descriptions", [{"steering": {"type": "continuous", "size": 1}}]
)
def test_single_topic_action_reaches_rpc(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """A vector action is routed to the sole continuous topic."""
    base = build_env([make_ready_feedback(), make_ready_feedback()])
    env = SingleTopicActionEnv(base, "steering")
    env.reset()
    action = np.array([0.25], dtype=np.float32)
    assert env.action_space.contains(action), "Expose the topic's Box space"
    env.step(action)
    (sent,) = base._client.actions
    assert set(sent["actions"]) == {"steering"}, "Route the selected topic"
    np.testing.assert_array_equal(sent["actions"]["steering"], action)


def test_step_rejects_an_action_outside_the_space(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """An out-of-range action is refused before any RPC is issued."""
    env = build_env([make_ready_feedback(), make_ready_feedback()])
    env.reset()

    with pytest.raises(ValueError, match="is invalid for action_space"):
        env.step(
            {
                "propeller_speeds": np.array([99, 0, 0], dtype=np.int64),
                "steering": np.array([0.0], dtype=np.float32),
                "expert_selector": 1,
            }
        )

    assert (
        env._client.actions == []
    ), "An invalid action must not reach the RPC layer"


def test_step_propagates_done_flag(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
    done_feedback: dict[str, Any],
    spec: WrapperSpec,
) -> None:
    """episode_done in feedback propagates to done=True."""
    env = build_env([make_ready_feedback(), done_feedback])
    env.reset()

    _, _, done, _ = _unpack_step(env.step(env.action_space.sample()), spec)
    assert done is True, "episode_done in the feedback must propagate to done."


def test_close_closes_rpc_client(monkeypatched_env: Any) -> None:
    """close() forwards to the RPC client."""
    client = monkeypatched_env._client
    monkeypatched_env.close()
    assert client.closed is True, "close() must forward to the RPC client."


def test_make_env_resolves_the_rpc_endpoint_from_the_network_config(
    monkeypatch: pytest.MonkeyPatch,
    spec: WrapperSpec,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """The YAML entry point builds the wrapper against the resolved endpoint.

    The host comes from the named node in the network config and the port
    from the agents config; the factory must return the flavor's own
    wrapper class.
    """
    monkeypatch.setattr(
        _CLIENT,
        lambda *args, **kwargs: FakePortalClient([make_ready_feedback()]),
    )
    network_config = MagicMock()
    network_config.get_node_by_name.return_value.host = "10.0.0.7"
    agents_config = AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="test",
        agents={"agent_0": AgentConfig()},
    )

    env = spec.make_env(
        {
            "env_node_name": "env",
            "agent_id": "agent_0",
            "action_descriptions": action_descriptions,
            "obs_shapes": obs_shapes,
            "obs_polling_freq": 100.0,
        },
        agents_config,
        network_config,
    )

    assert isinstance(
        env, spec.env_cls
    ), f"make_env must build the wrapper the spec names, got {type(env)}"
    network_config.get_node_by_name.assert_called_once_with("env")
    assert (
        env.rpc_host == "10.0.0.7"
    ), f"The host must be resolved from the network config, got {env.rpc_host}"
    assert (
        env.rpc_port == 5555
    ), f"The port must be resolved from the network config, got {env.rpc_port}"


def test_make_env_advertises_enabled_phase_clock_without_mutating_config(
    monkeypatch: pytest.MonkeyPatch,
    spec: WrapperSpec,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """The shared factory adds the optional clock shape for both APIs."""
    monkeypatch.setattr(
        _CLIENT,
        lambda *args, **kwargs: FakePortalClient([make_ready_feedback()]),
    )
    network_config = MagicMock()
    network_config.get_node_by_name.return_value.host = "localhost"
    agents_config = AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="test",
        agents={"agent_0": AgentConfig(phase_clock_hz=1.0)},
    )
    original_shapes = dict(obs_shapes)

    env = spec.make_env(
        {
            "env_node_name": "env",
            "agent_id": "agent_0",
            "action_descriptions": action_descriptions,
            "obs_shapes": obs_shapes,
            "obs_polling_freq": 100.0,
        },
        agents_config,
        network_config,
    )

    assert env.observation_space[PHASE_CLOCK_OBS_KEY].shape == (
        2,
    ), "Enabled phase-clock must yield a Box of shape (2,)"
    assert (
        obs_shapes == original_shapes
    ), f"make_env must not mutate the caller's obs_shapes, got {obs_shapes}"


def test_gym_step_returns_the_four_tuple(
    monkeypatch: pytest.MonkeyPatch,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """The Gym wrapper keeps the legacy ``(obs, reward, done, info)`` shape."""
    client = FakePortalClient([make_ready_feedback(), make_ready_feedback()])
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)

    env = FlowGamesGymEnv(
        agent_id="agent_0",
        rpc_host="localhost",
        rpc_port=5000,
        action_descriptions=action_descriptions,
        obs_shapes=obs_shapes,
        obs_polling_freq=100.0,
    )
    env.reset()

    result = env.step(env.action_space.sample())
    assert (
        len(result) == 4
    ), f"Gym's step must return a 4-tuple, got {len(result)} elements"
    assert (
        result[2] is False
    ), f"The Gym wrapper's third element is done, got {result[2]}"


@pytest.mark.parametrize("episode_done", [False, True])
def test_gymnasium_step_returns_five_tuple_and_never_truncates(
    monkeypatch: pytest.MonkeyPatch,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
    done_feedback: dict[str, Any],
    episode_done: bool,
) -> None:
    """Gymnasium's ``terminated`` carries done and ``truncated`` stays False.

    The environment imposes no time limit of its own, so truncation is
    always the caller's business: whether or not the episode ends, the
    wrapper reports ``truncated=False`` and an empty ``info``.
    """
    second = done_feedback if episode_done else make_ready_feedback()
    client = FakePortalClient([make_ready_feedback(), second])
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)

    env = FlowGamesGymnasiumEnv(
        agent_id="agent_0",
        rpc_host="localhost",
        rpc_port=5000,
        action_descriptions=action_descriptions,
        obs_shapes=obs_shapes,
        obs_polling_freq=100.0,
    )
    env.reset()

    result = env.step(env.action_space.sample())
    assert (
        len(result) == 5
    ), f"Gymnasium's step must return a 5-tuple, got {len(result)} elements"
    _, _, terminated, truncated, info = result
    assert (
        terminated is episode_done
    ), f"Gymnasium's terminated must carry done, got {terminated}"
    assert (
        truncated is False
    ), "The wrapper imposes no time limit, so it must never truncate"
    assert info == {}, f"step() carries no info in these wrappers, got {info}"


@pytest.fixture
def partial_feedback() -> dict[str, Any]:
    """An async partial delivery: ready, but missing a spec topic.

    The environment hands these to async-obs agents routinely in the
    first polls after an episode transition, before every publisher has
    produced a sample.
    """
    return {
        "ready": True,
        "complete": False,
        "observation": {
            "velocity": np.array([1.0, 2.0], dtype=np.float32),
        },
        "reward": None,
        "episode_done": False,
        "run_done": False,
    }


def test_reset_waits_through_partial_deliveries(
    build_env: Callable[[list[dict[str, Any]]], Any],
    partial_feedback: dict[str, Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """reset() polls past partial deliveries instead of crashing on them."""
    env = build_env([dict(partial_feedback), make_ready_feedback()])
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result
    assert set(obs) == {"velocity", "pressure"}, (
        "reset() must return the first complete delivery, not raise on "
        "the partial one that precedes it."
    )


def test_step_waits_through_partial_deliveries(
    build_env: Callable[[list[dict[str, Any]]], Any],
    partial_feedback: dict[str, Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """step() also skips partial deliveries until a complete one."""
    env = build_env(
        [make_ready_feedback(), dict(partial_feedback), make_ready_feedback()]
    )
    env.reset()
    result = env.step(env.action_space.sample())
    reward = result[1]
    assert reward == pytest.approx(1.0), (
        "step() must return the complete delivery's reward, not the "
        "partial delivery's None."
    )


def test_polling_raises_after_the_completeness_timeout(
    monkeypatch: pytest.MonkeyPatch,
    spec: WrapperSpec,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    partial_feedback: dict[str, Any],
) -> None:
    """Partial-only deliveries end in a diagnosable error, not a hang."""
    client = FakePortalClient([], exhausted_feedback=partial_feedback)
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    env = spec.env_cls(
        agent_id="agent_0",
        rpc_host="localhost",
        rpc_port=5000,
        action_descriptions=action_descriptions,
        obs_shapes=obs_shapes,
        obs_polling_freq=1000.0,
        obs_timeout=0.05,
    )
    with pytest.raises(RuntimeError, match="Only partial observations"):
        env.reset()


def test_blocked_polls_never_trip_the_partial_timeout(
    monkeypatch: pytest.MonkeyPatch,
    spec: WrapperSpec,
    action_descriptions: dict[str, dict[str, Any]],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """A blocked environment (reset, settle) is waited out indefinitely."""
    blocked = {
        "ready": False,
        "observation": None,
        "reward": None,
        "episode_done": False,
        "run_done": False,
    }
    feedbacks = [dict(blocked) for _ in range(20)] + [make_ready_feedback()]
    client = FakePortalClient(feedbacks)
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    env = spec.env_cls(
        agent_id="agent_0",
        rpc_host="localhost",
        rpc_port=5000,
        action_descriptions=action_descriptions,
        obs_shapes=obs_shapes,
        obs_polling_freq=1000.0,
        obs_timeout=0.005,
    )
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result
    assert set(obs) == {"velocity", "pressure"}, (
        "Blocked polls must wait out the environment's reset, however "
        "long it takes relative to the observation timeout."
    )


def test_reset_raises_run_done_when_the_run_is_over(
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """A reset poll against a finished run raises instead of spinning.

    An RL driver that overruns the episode budget (its rollout buffer is
    collected in full chunks) resets into a run that will never deliver
    again; the typed exception is what lets it stop and save.
    """
    run_over = {
        "ready": False,
        "observation": None,
        "reward": None,
        "episode_done": False,
        "run_done": True,
    }
    env = build_env([make_ready_feedback(), run_over])
    env.reset()
    with pytest.raises(FlowGamesRunDoneError):
        env.reset()


def test_finish_run_acknowledges_shutdown_without_reset_or_action(
    monkeypatched_env: Any,
) -> None:
    """A finite agent stops explicitly, even before its episode budget ends."""
    env = monkeypatched_env
    env._client.finish_run = MagicMock(return_value=None)
    env._rpc_result = MagicMock(return_value=None)
    env.poll_observations = MagicMock(
        side_effect=[
            FlowGamesFeedback(
                ready=False, observation=None, reward=None, episode_done=True
            ),
            FlowGamesFeedback(
                ready=False, observation=None, reward=None, run_done=True
            ),
        ]
    )
    env.reset = MagicMock()
    env.finish_run()
    env._client.finish_run.assert_called_once_with()
    assert (
        env.poll_observations.call_count == 2
    ), "Acknowledge run_done, not just episode_done"
    env.reset.assert_not_called()
    assert env._client.actions == [], "Completion does not move actuators"


def test_finish_after_observed_shutdown_does_not_repeat_rpc(
    monkeypatched_env: Any,
) -> None:
    """The server may already be closing after run_done was acknowledged."""
    env = monkeypatched_env
    env._run_done = True
    env._client.finish_run = MagicMock()
    env.finish_run()
    env._client.finish_run.assert_not_called()


def test_mixed_action_payloads(
    action_descriptions: dict[str, dict[str, Any]],
    build_env: Callable[[list[dict[str, Any]]], Any],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """Each topic selects its payload keys independently of quantization."""
    action_descriptions["propeller_speeds"]["action_keys"] = ["7", "8", "9"]
    action_descriptions["steering"]["action_keys"] = ["angle"]
    action_descriptions["foil"] = {"type": "continuous", "size": 2}
    env = build_env([make_ready_feedback(), make_ready_feedback()])
    env.reset()
    env.step(
        {
            "propeller_speeds": np.array([0, 2, 4]),
            "steering": np.array([0.25], dtype=np.float32),
            "foil": np.array([-0.5, 0.5], dtype=np.float32),
            "expert_selector": 1,
        }
    )
    sent = env._client.actions[0]["actions"]
    assert sent["propeller_speeds"] == {
        "7": -1.0,
        "8": 0.0,
        "9": 1.0,
    }, "Quantize before assigning keys"
    assert sent["steering"] == {"angle": 0.25}, "Use device-defined field names"
    np.testing.assert_array_equal(sent["foil"], [-0.5, 0.5])
    assert sent["expert_selector"] == 1, "Preserve scalar actions"


def test_reset_submits_steps_before_polling(monkeypatched_env: Any) -> None:
    """The environment receives serialized commands before readiness polling."""
    env = monkeypatched_env
    command = FlowGamesCmd(command="move", data={"pose": [0.1, -0.2]})
    env.reset(options={"reset_steps": [[("foil", command)]]})
    assert env._client.calls[:2] == [
        "prepare_episode",
        "get_obs",
    ], "Submit before polling"
    assert env._client.reset_steps == [
        ("agent_0", [[("foil", command.to_dict())]])
    ], "Serialize reset commands for RPC"


def test_scalar_observation_age_roundtrips_through_wrapper(
    build_env: Callable[[list[dict[str, Any]]], Any],
    obs_shapes: dict[str, tuple[int, ...]],
    make_ready_feedback: Callable[[], dict[str, Any]],
) -> None:
    """Both wrapper APIs expose configured age scalars in their spaces."""
    obs_shapes["velocity_age_s"] = ()
    feedback = make_ready_feedback()
    feedback["observation"]["velocity_age_s"] = 0.125
    env = build_env([feedback])
    observation, _info = env.reset()
    assert np.shape(observation["velocity_age_s"]) == (), "Age stays scalar"
    assert observation["velocity_age_s"] == pytest.approx(
        0.125
    ), "The wrapper must preserve elapsed seconds"
    assert env.observation_space.contains(
        observation
    ), "Age-bearing feedback must match the advertised observation space"


@pytest.mark.parametrize("terminal_accepted", [True, False])
def test_observation_transform_tracks_completed_steps_and_resets(
    monkeypatch: pytest.MonkeyPatch,
    spec: WrapperSpec,
    make_ready_feedback: Callable[[], dict[str, Any]],
    terminal_accepted: bool,
) -> None:
    """Derived inputs advance only on complete steps and restart on reset."""
    partial = {**make_ready_feedback(), "complete": False}
    terminal = {
        "ready": False,
        "complete": False,
        "episode_done": True,
        "observation": None,
        "reward": None,
    }
    client = FakePortalClient(
        [
            make_ready_feedback(),
            partial,
            make_ready_feedback(),
            make_ready_feedback(),
            terminal,
            make_ready_feedback(),
            make_ready_feedback(),
        ]
    )
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    calls = []

    def transform(sensors: dict, step: int, previous: dict) -> dict:
        calls.append(step)
        return {
            "derived": np.array(
                [step / 4, previous.get("steering", [0])[0]], dtype=np.float32
            )
        }

    network = MagicMock()
    network.get_node_by_name.return_value.host = "localhost"
    env = spec.make_env(
        {
            "env_node_name": "env",
            "agent_id": "agent_0",
            "action_descriptions": {
                "steering": {"type": "continuous", "size": 1}
            },
            "obs_shapes": {"derived": (2,)},
            "obs_polling_freq": 100.0,
            "observation_transform": transform,
        },
        AgentsConfig(
            obs_barrier=False,
            env_agent_rpc_port=5555,
            env_agent_server_name="test",
            agents={"agent_0": AgentConfig()},
        ),
        network,
    )
    initial, _ = env.reset()
    np.testing.assert_array_equal(initial["derived"], [0, 0])
    action = {"steering": np.array([0.5], dtype=np.float32)}
    observed, _, done, _ = _unpack_step(env.step(action), spec)
    assert not done, "The first complete feedback is a normal step"
    np.testing.assert_array_equal(observed["derived"], [0.25, 0.5])
    action["steering"][:] = -0.5
    np.testing.assert_array_equal(env._previous_action["steering"], [0.5])
    env._perform_action = lambda _: FakeFuture(False)
    with pytest.raises(RuntimeError, match="Action rejected"):
        env.step(action)
    env._perform_action = lambda _: FakeFuture(terminal_accepted)
    final, _, done, _ = _unpack_step(env.step(action), spec)
    assert done, "An episode boundary ends the step"
    assert final is observed, "Terminal repeats keep the cached derived inputs"
    initial, _ = env.reset()
    np.testing.assert_array_equal(initial["derived"], [0, 0])
    env._perform_action = client.perform_action
    observed, _, _, _ = _unpack_step(env.step(action), spec)
    np.testing.assert_array_equal(observed["derived"], [0.25, -0.5])
    assert set(observed) == {
        "derived"
    }, "The transform controls the policy's whole input set"
    assert calls == [
        0,
        1,
        0,
        1,
    ], "Only complete steps and resets invoke the transform"
    env.close()


@pytest.mark.parametrize("accepted", [True, False])
def test_terminal_reward_can_be_zero_without_repeating_a_delivery(
    monkeypatch: pytest.MonkeyPatch,
    spec: WrapperSpec,
    make_ready_feedback: Callable[[], dict[str, Any]],
    accepted: bool,
) -> None:
    """The opt-in terminal zero preserves the sum of fresh rewards."""
    first = {**make_ready_feedback(), "reward": 0.0}
    second = {**make_ready_feedback(), "reward": 3.5}
    terminal = {
        "ready": False,
        "complete": False,
        "episode_done": True,
        "observation": None,
        "reward": None,
    }
    client = FakePortalClient([first, second, terminal])
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    network = MagicMock()
    network.get_node_by_name.return_value.host = "localhost"
    env = spec.make_env(
        {
            "env_node_name": "env",
            "agent_id": "agent_0",
            "action_descriptions": {
                "steering": {"type": "continuous", "size": 1}
            },
            "obs_shapes": {"pressure": (1,), "velocity": (2,)},
            "obs_polling_freq": 100.0,
            "repeat_terminal_reward": False,
        },
        AgentsConfig(
            obs_barrier=False,
            env_agent_rpc_port=5555,
            env_agent_server_name="test",
            agents={"agent_0": AgentConfig()},
        ),
        network,
    )
    env.reset()
    action = {"steering": np.zeros(1, dtype=np.float32)}
    _, reward, done, _ = _unpack_step(env.step(action), spec)
    assert reward == 3.5, "Deliver the fresh reward unchanged"
    assert not done, "A fresh delivery is not a terminal notification"
    client.perform_action = lambda action: FakeFuture(accepted)
    env._perform_action = client.perform_action
    # The same notification can follow an accepted or rejected last action.
    _, last_reward, done, _ = _unpack_step(env.step(action), spec)
    assert done, "The lifecycle notification ends the episode"
    assert last_reward == 0, "A lifecycle notification earns no reward"
    assert (
        reward + last_reward == 3.5
    ), "The terminal handshake must not change the return"
    env.close()


@pytest.mark.parametrize("value", [None, 0, "false"])
def test_terminal_reward_option_rejects_non_boolean_values(
    spec: WrapperSpec,
    value: Any,
) -> None:
    """An invalid terminal reward policy fails before opening the connection."""
    with pytest.raises(ValueError, match="repeat_terminal_reward"):
        spec.env_cls(
            agent_id="agent_0",
            rpc_host="localhost",
            rpc_port=5555,
            action_descriptions={"cmd": {"type": "continuous", "size": 1}},
            obs_shapes={},
            obs_polling_freq=30,
            repeat_terminal_reward=value,
        )

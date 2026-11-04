"""Tests for AgentsConfig.make validation and async-agent handling."""

from typing import Any

import pytest

from flowgames.agents import types as agent_types
from flowgames.agents.types import AgentConfig, AgentsConfig, VideoLogSpec


@pytest.mark.parametrize(
    "frequency",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_agent_config_rejects_invalid_phase_clock_frequency(
    frequency: float,
) -> None:
    """Phase-clock frequency must be finite, numeric, and strictly positive."""
    with pytest.raises(ValueError, match="phase_clock_hz"):
        AgentConfig(phase_clock_hz=frequency)


@pytest.mark.parametrize("frequency", [None, 0.5, 1, 3.25])
def test_agent_config_accepts_valid_phase_clock_frequency(
    frequency: float | None,
) -> None:
    """A clock is optional; positive finite frequencies enable it."""
    config = AgentConfig(phase_clock_hz=frequency)
    assert (
        config.phase_clock_hz == frequency
    ), "AgentConfig must preserve a valid phase-clock frequency."


def test_agent_config_update_preserves_or_sets_phase_clock_frequency() -> None:
    """Clock updates distinguish omission, replacement, and explicit None."""
    enabled = AgentConfig(phase_clock_hz=1.0)
    assert (
        enabled.update().phase_clock_hz == 1.0
    ), "Omitting phase_clock_hz must preserve the existing frequency."
    assert (
        enabled.update(phase_clock_hz=2.0).phase_clock_hz == 2.0
    ), "Supplying a frequency must replace the existing frequency."
    assert (
        enabled.update(phase_clock_hz=None).phase_clock_hz is None
    ), "Explicit None must disable the phase clock."


def test_agent_config_rejects_reserved_phase_clock_topic() -> None:
    """The derived clock cannot also be configured as a sensor topic."""
    with pytest.raises(ValueError, match="reserved"):
        AgentConfig(obs_spec=["phase_clock"], phase_clock_hz=1.0)


def _make(
    async_obs_agents: set[str] | None = None,
    async_action_agents: set[str] | None = None,
) -> AgentsConfig:
    """Build a two-agent config ('A', 'V') with the given async sets."""
    return AgentsConfig.make(
        obs_barrier=True,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        game={"A": "zero_reward", "V": "zero_reward"},
        obs_specs={"A": ["obs1"], "V": ["obs2"]},
        async_obs_agents=async_obs_agents,
        async_action_agents=async_action_agents,
    )


def test_make_both_sets_make_an_agent_fully_async() -> None:
    """An agent listed in both sets is async on obs AND actions."""
    cfg = _make(async_obs_agents={"V"}, async_action_agents={"V"})
    assert (
        cfg.agents["V"].async_obs is True
    ), "An agent in both sets is async on obs."
    assert (
        cfg.agents["V"].async_actions is True
    ), "An agent in both sets is async on actions."
    assert (
        cfg.agents["A"].async_obs is False
    ), "An agent in neither set stays sync on obs."
    assert (
        cfg.agents["A"].async_actions is False
    ), "An agent in neither set stays sync on actions."


def test_make_async_obs_only() -> None:
    """async_obs_agents marks only the obs side async."""
    cfg = _make(async_obs_agents={"V"})
    assert (
        cfg.agents["V"].async_obs is True
    ), "async_obs_agents must mark the obs side async."
    assert (
        cfg.agents["V"].async_actions is False
    ), "async_obs_agents must leave the action side sync."


def test_make_async_actions_only() -> None:
    """async_action_agents marks only the action side async."""
    cfg = _make(async_action_agents={"V"})
    assert (
        cfg.agents["V"].async_obs is False
    ), "async_action_agents must leave the obs side sync."
    assert (
        cfg.agents["V"].async_actions is True
    ), "async_action_agents must mark the action side async."


def test_make_defaults_all_agents_sync() -> None:
    """Without async sets, every agent is synchronous on both."""
    cfg = _make()
    assert all(
        not a.async_obs and not a.async_actions for a in cfg.agents.values()
    ), f"Without async sets every agent stays sync: {cfg.agents}"


@pytest.mark.parametrize("kwarg", ["async_obs_agents", "async_action_agents"])
def test_make_rejects_unknown_async_agent(kwarg: str) -> None:
    """Async sets referencing an unknown agent are rejected."""
    with pytest.raises(ValueError, match=rf"{kwarg} contains unknown"):
        _make(**{kwarg: {"ghost"}})


def test_make_rejects_filters_for_unknown_agent() -> None:
    """A filter block cannot silently target an absent agent."""
    with pytest.raises(ValueError, match=r"unknown agent IDs: \['ghost'\]"):
        AgentsConfig.make(
            obs_barrier=True,
            env_agent_rpc_port=5555,
            env_agent_server_name="env",
            game={"A": "zero_reward"},
            obs_specs={"A": ["obs1"]},
            filters_config={"ghost": {}},
        )


def test_empty_filter_chain_compiles_to_none() -> None:
    """An empty filter list leaves the observation or action unchanged."""
    assert (
        AgentsConfig._compile_filter_step([]) is None
    ), "An empty filter chain must compile to None, not an active filter."


def _validation_kwargs(**overrides: Any) -> dict[str, Any]:
    """Build the complete input validator call with valid defaults."""
    values: dict[str, Any] = {
        "obs_barrier": True,
        "env_agent_rpc_port": 5555,
        "env_agent_server_name": "env",
        "game": {"A": "zero_reward"},
        "obs_specs": {"A": ["obs"]},
        "filters_config": None,
        "video_logs": None,
        "async_obs_agents": None,
        "async_action_agents": None,
    }
    values.update(overrides)
    return values


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"obs_barrier": 1}, "obs_barrier"),
        ({"env_agent_rpc_port": "5555"}, "env_agent_rpc_port"),
        ({"env_agent_server_name": 1}, "env_agent_server_name"),
        ({"game": []}, "game must"),
        ({"obs_specs": []}, "obs_specs must"),
        ({"obs_specs": {"A": "obs"}}, "must be lists"),
        ({"obs_specs": {"A": [1]}}, "topics.*strings"),
        ({"filters_config": 1}, "filters_config must"),
    ],
)
def test_make_input_validator_rejects_invalid_top_level_values(
    overrides: dict[str, Any], match: str
) -> None:
    """Each public input has a field-specific validation failure."""
    with pytest.raises(ValueError, match=match):
        agent_types._validate_agents_make_inputs(
            **_validation_kwargs(**overrides)
        )


def test_make_input_validator_accepts_complete_valid_values() -> None:
    """The extracted validation helper accepts the documented contract."""
    agent_types._validate_agents_make_inputs(
        **_validation_kwargs(
            async_obs_agents={"A"},
            async_action_agents={"A"},
            filters_config={"A": {}},
            video_logs={
                "A": {"obs": VideoLogSpec(num_frames=2, frame_shape=(2, 2))}
            },
        )
    )


@pytest.mark.parametrize(
    ("video_logs", "obs_specs", "match"),
    [
        ([], {"A": ["obs"]}, "must be a dictionary"),
        ({"A": []}, {"A": ["obs"]}, "must be dictionaries"),
        ({1: {}}, {1: ["obs"]}, "Agent IDs.*strings"),
        ({"ghost": {}}, {"A": ["obs"]}, "not found in obs_specs"),
        ({"A": {"other": object()}}, {"A": ["obs"]}, "not found"),
        ({"A": {1: object()}}, {"A": [1]}, "Topic names.*strings"),
        ({"A": {"obs": object()}}, {"A": ["obs"]}, "VideoLogSpecs"),
    ],
)
def test_video_log_validator_rejects_malformed_nested_values(
    video_logs: Any,
    obs_specs: Any,
    match: str,
) -> None:
    """Nested video-log errors identify their agent/topic contract."""
    with pytest.raises(ValueError, match=match):
        agent_types._validate_video_logs(video_logs, obs_specs)


def test_video_log_validator_allows_none() -> None:
    """Omitting video logging is a valid no-op."""
    agent_types._validate_video_logs(None, {"A": ["obs"]})


def test_load_filters_config_loads_path_and_validates_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path is loaded once and valid observation/action blocks survive."""
    loaded = {
        "A": {
            "observation_filters": {"obs": []},
            "action_filters": {"act": [{}]},
        }
    }

    def _load(_: str) -> dict[str, Any]:
        return loaded

    monkeypatch.setattr(agent_types, "load_configuration", _load)

    result = agent_types._load_filters_config("filters.yaml", {"A": ["obs"]})

    assert result is loaded, "The validated loaded configuration was replaced."


@pytest.mark.parametrize(
    ("filters", "match"),
    [
        ({"ghost": {}}, "unknown agent IDs"),
        ({"A": {"unknown": {}}}, "Unknown filter type"),
        ({"A": {"observation_filters": []}}, "must be a dictionary"),
        (
            {"A": {"observation_filters": {"obs": {}}}},
            "must be lists",
        ),
    ],
)
def test_load_filters_config_rejects_invalid_structure(
    filters: dict[str, Any], match: str
) -> None:
    """Malformed filter trees fail before filter compilation."""
    with pytest.raises(ValueError, match=match):
        agent_types._load_filters_config(filters, {"A": ["obs"]})


def test_load_filters_config_none_is_empty() -> None:
    """Omitted filter configuration normalizes to an empty mapping."""
    assert (
        agent_types._load_filters_config(None, {"A": ["obs"]}) == {}
    ), "No filter configuration should produce no agent filters."


@pytest.mark.parametrize(
    "reward_specs",
    [[], {"A": "torque"}, {"A": [1]}, {"ghost": ["torque"]}],
)
def test_make_rejects_invalid_reward_specs(reward_specs: Any) -> None:
    """Reward dependencies must name known agents and string topics."""
    with pytest.raises(ValueError, match="reward"):
        AgentsConfig.make(**_validation_kwargs(reward_specs=reward_specs))


def test_make_reward_specs_defaults_and_update() -> None:
    """Reward dependencies are optional per agent and survive updates."""
    cfg = AgentsConfig.make(
        **_validation_kwargs(
            obs_specs={"A": ["obs"], "V": []},
            game={"A": "zero_reward", "V": "zero_reward"},
            reward_specs={"A": ["torque"]},
        )
    )
    assert cfg.agents["A"].reward_spec == ["torque"], "Keep reward topics."
    assert cfg.agents["V"].reward_spec == [], "Omitted agents need no reward."
    assert cfg.agents["A"].update().reward_spec == ["torque"], "Keep on update."
    assert (
        cfg.agents["A"].update(reward_spec=[]).reward_spec == []
    ), "Allow clear."

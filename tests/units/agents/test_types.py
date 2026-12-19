"""Tests for AgentsConfig.make validation and async-agent handling."""

from typing import Any

import goggles as gg
import numpy as np
import pytest

from flowgames.agents import types as agent_types
from flowgames.agents.types import AgentConfig, AgentsConfig, VideoLogSpec
from flowgames.environment.filters import FLOWGAMES_FILTERS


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
        AgentConfig(
            obs_spec=[{"topic": "phase_clock", "include_age": False}],
            phase_clock_hz=1.0,
        )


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
        obs_specs={
            "A": [{"topic": "obs1", "include_age": False}],
            "V": [{"topic": "obs2", "include_age": False}],
        },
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
            obs_specs={"A": [{"topic": "obs1", "include_age": False}]},
            filters_config={"ghost": {}},
        )


def test_empty_filter_chain_compiles_to_none() -> None:
    """An empty filter list leaves the observation or action unchanged."""
    assert (
        AgentsConfig._compile_filter_step([]) is None
    ), "An empty filter chain must compile to None, not an active filter."


def test_filter_compiler_uses_custom_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent filters use the registered name when validating and compiling."""
    monkeypatch.setitem(
        FLOWGAMES_FILTERS, "SensorScale", gg.filters.ScaleFilter
    )
    step = AgentsConfig._compile_filter_step(
        [{"type": "SensorScale", "parameters": {"scale": 3}}]
    )
    assert step is not None, "A configured filter must produce a step"
    assert float(step(np.asarray(2.0))) == 6.0, "Apply the registered filter"


def test_agent_filters_reject_boolean_window() -> None:
    """A boolean window must fail before the agent begins filtering."""
    with pytest.raises(ValueError, match=r"filter_configs.*window_size"):
        AgentsConfig._compile_filter_step(
            [{"type": "AverageFilter", "parameters": {"window_size": True}}]
        )


def _validation_kwargs(**overrides: Any) -> dict[str, Any]:
    """Build the complete input validator call with valid defaults."""
    values: dict[str, Any] = {
        "obs_barrier": True,
        "env_agent_rpc_port": 5555,
        "env_agent_server_name": "env",
        "game": {"A": "zero_reward"},
        "obs_specs": {"A": [{"topic": "obs", "include_age": False}]},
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
        ({"obs_specs": {"A": "obs"}}, "must be a list"),
        (
            {"obs_specs": {"A": [{"topic": 1, "include_age": False}]}},
            "topics.*strings",
        ),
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
        (
            [],
            {"A": [{"topic": "obs", "include_age": False}]},
            "must be a dictionary",
        ),
        (
            {"A": []},
            {"A": [{"topic": "obs", "include_age": False}]},
            "must be dictionaries",
        ),
        (
            {1: {}},
            {1: [{"topic": "obs", "include_age": False}]},
            "Agent IDs.*strings",
        ),
        (
            {"ghost": {}},
            {"A": [{"topic": "obs", "include_age": False}]},
            "not found in obs_specs",
        ),
        (
            {"A": {"other": object()}},
            {"A": [{"topic": "obs", "include_age": False}]},
            "not found",
        ),
        (
            {"A": {1: object()}},
            {"A": [{"topic": 1, "include_age": False}]},
            "Topic names.*strings",
        ),
        (
            {"A": {"obs": object()}},
            {"A": [{"topic": "obs", "include_age": False}]},
            "VideoLogSpecs",
        ),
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
    agent_types._validate_video_logs(
        None, {"A": [{"topic": "obs", "include_age": False}]}
    )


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

    result = agent_types._load_filters_config(
        "filters.yaml", {"A": [{"topic": "obs", "include_age": False}]}
    )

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
        agent_types._load_filters_config(
            filters, {"A": [{"topic": "obs", "include_age": False}]}
        )


def test_load_filters_config_none_is_empty() -> None:
    """Omitted filter configuration normalizes to an empty mapping."""
    assert (
        agent_types._load_filters_config(
            None, {"A": [{"topic": "obs", "include_age": False}]}
        )
        == {}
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
            obs_specs={"A": [{"topic": "obs", "include_age": False}], "V": []},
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


def test_factory_and_update_preserve_pacing_and_age_flags() -> None:
    """Experiment builders expose the same options as direct configuration."""
    config = AgentsConfig.make(
        obs_barrier=False,
        env_agent_rpc_port=0,
        env_agent_server_name="test",
        game={"A": "zero_reward"},
        obs_specs={"A": [{"topic": "sensor", "include_age": True}]},
        async_obs_agents={"A"},
        async_action_agents={"A"},
        reuse_observations_agents={"A"},
        min_obs_intervals_s={"A": 0.1},
        min_action_intervals_s={"A": 0.2},
    )
    agent = config.agents["A"].update(reward_fn="other")
    assert agent.obs_spec == [
        {"topic": "sensor", "include_age": True}
    ], "Preserve age flags"
    assert agent.reuse_observations, "Preserve cached delivery mode"
    assert agent.min_obs_interval_s == 0.1, "Preserve observation pacing"
    assert agent.min_action_interval_s == 0.2, "Preserve action pacing"
    assert (
        agent.update(min_obs_interval_s=0).min_obs_interval_s == 0
    ), "Zero must explicitly disable pacing"


@pytest.mark.parametrize(
    "field", ["min_obs_interval_s", "min_action_interval_s"]
)
@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), True])
def test_invalid_intervals_fail_before_experiment_start(field, value) -> None:
    """Invalid intervals cannot silently disable throttling or hang RPCs."""
    with pytest.raises(ValueError, match=field):
        AgentConfig(**{field: value})


def test_age_key_collision_rejected() -> None:
    """Derived age observations cannot overwrite a real observation."""
    with pytest.raises(ValueError, match="collision"):
        AgentConfig(
            obs_spec=[
                {"topic": "sensor", "include_age": True},
                {"topic": "sensor_age_s", "include_age": False},
            ]
        )


@pytest.mark.parametrize(
    "options",
    [
        {"reuse_observations": True},
        {"obs_spec": [{"topic": "sensor", "include_age": 1}]},
    ],
)
def test_cached_mode_and_age_flags_reject_ambiguous_configuration(
    options: dict[str, Any],
) -> None:
    """Cached sync mode and non-boolean age flags must not silently apply."""
    with pytest.raises(
        ValueError, match=r"requires async_obs|must be booleans"
    ):
        AgentConfig(**options)


@pytest.mark.parametrize(
    "option",
    [
        "min_obs_intervals_s",
        "min_action_intervals_s",
        "reuse_observations_agents",
    ],
)
def test_timing_options_reject_unknown_agents(option: str) -> None:
    """A misspelled agent ID must not silently disable its pacing settings."""
    options: dict[str, Any] = {
        option: (
            {"missing"}
            if option == "reuse_observations_agents"
            else {"missing": 0.1}
        )
    }
    with pytest.raises(ValueError, match="unknown agent IDs"):
        AgentsConfig.make(
            obs_barrier=False,
            env_agent_rpc_port=0,
            env_agent_server_name="test",
            game={"A": "zero_reward"},
            obs_specs={"A": []},
            **options,
        )


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (["sensor"], "dictionary"),
        ({"sensor": True}, "list"),
        ([1], "dictionary"),
        ([{}], "topic and include_age"),
        ([{"topic": "sensor"}], "topic and include_age"),
        ([{"include_age": True}], "topic and include_age"),
        (
            [{"topic": "sensor", "include_age": True, "extra": 1}],
            "topic and include_age",
        ),
        ([{"topic": 1, "include_age": False}], "topics.*strings"),
        ([{"topic": "sensor", "include_age": 1}], "booleans"),
        ([{"topic": "sensor", "include_age": "false"}], "booleans"),
        ([{"topic": "sensor", "include_age": None}], "booleans"),
        (
            [
                {"topic": "sensor", "include_age": True},
                {"topic": "sensor", "include_age": False},
            ],
            "duplicate",
        ),
    ],
)
@pytest.mark.parametrize("entry_point", ["direct", "factory", "update"])
def test_observation_entries_reject_invalid_formats(
    spec: Any, match: str, entry_point: str
) -> None:
    """Every configuration entry point enforces the same explicit schema."""
    if entry_point == "factory":
        with pytest.raises(ValueError, match=match):
            AgentsConfig.make(**_validation_kwargs(obs_specs={"A": spec}))
    elif entry_point == "update":
        with pytest.raises(ValueError, match=match):
            AgentConfig().update(obs_spec=spec)
    else:
        with pytest.raises(ValueError, match=match):
            AgentConfig(obs_spec=spec)


def test_observation_entries_preserve_order_and_source_topic_consumers() -> (
    None
):
    """Age metadata does not change filter or video-log topic matching."""
    video = VideoLogSpec(num_frames=2, frame_shape=(2, 2))
    config = AgentsConfig.make(
        **_validation_kwargs(
            obs_specs={
                "A": [
                    {"topic": "camera", "include_age": True},
                    {"topic": "speed", "include_age": False},
                ]
            },
            filters_config={"A": {"observation_filters": {"camera": []}}},
            video_logs={"A": {"camera": video}},
        )
    )
    agent = config.agents["A"]
    assert agent.obs_topics == [
        "camera",
        "speed",
    ], "Preserve source topic order."
    assert agent.video_log == {
        "camera": video
    }, "Video logs target source topics."
    assert (
        agent.update().obs_spec == agent.obs_spec
    ), "Updates retain all metadata."
    replaced = agent.update(obs_spec=[{"topic": "speed", "include_age": True}])
    assert replaced.obs_topics == [
        "speed"
    ], "Replacement updates source topics."
    assert replaced.obs_spec[0]["include_age"], "Replacement updates age flags."

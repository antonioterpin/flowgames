"""Tests for AgentsConfig.make async-agent handling."""

import pytest

from flowgames.agents.types import AgentsConfig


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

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
    assert cfg.agents["V"].async_obs is True
    assert cfg.agents["V"].async_actions is True
    assert cfg.agents["A"].async_obs is False
    assert cfg.agents["A"].async_actions is False


def test_make_async_obs_only() -> None:
    """async_obs_agents marks only the obs side async."""
    cfg = _make(async_obs_agents={"V"})
    assert cfg.agents["V"].async_obs is True
    assert cfg.agents["V"].async_actions is False


def test_make_async_actions_only() -> None:
    """async_action_agents marks only the action side async."""
    cfg = _make(async_action_agents={"V"})
    assert cfg.agents["V"].async_obs is False
    assert cfg.agents["V"].async_actions is True


def test_make_defaults_all_agents_sync() -> None:
    """Without async sets, every agent is synchronous on both."""
    cfg = _make()
    assert all(
        not a.async_obs and not a.async_actions for a in cfg.agents.values()
    )


def test_make_rejects_unknown_async_agent() -> None:
    """Async sets referencing an unknown agent are rejected."""
    with pytest.raises(ValueError, match=r"async_obs_agents contains unknown"):
        _make(async_obs_agents={"ghost"})
    with pytest.raises(
        ValueError, match=r"async_action_agents contains unknown"
    ):
        _make(async_action_agents={"ghost"})

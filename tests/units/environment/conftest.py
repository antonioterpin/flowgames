"""Shared fixtures for the environment test suite."""

from collections.abc import Callable

import pytest

from flowgames.agents.types import AgentConfig, AgentsConfig, ObservationSpec


@pytest.fixture
def base_env_config() -> dict:
    """Base environment config common to all tests."""
    return {
        "env_node_name": "env",
        "info_topic": "system.info",
        "command_topics": {},
        "reset_spec": [],
        "first_episode_number": 0,
        "experiment": "test",
        "training_run_name": "test",
        "use_wandb": False,
    }


@pytest.fixture
def make_agents_config() -> Callable[..., AgentsConfig]:
    """Factory for agents configs across the FSM's sync/async mode space.

    ``sync_actions``/``sync_obs`` translate to the per-agent model:
    ``obs_barrier = sync_obs``; every agent's ``async_actions`` is
    ``not sync_actions`` unless the agent is named in
    ``async_action_agents``. ``async_obs_agents``/``async_action_agents``
    additionally mark the named agents async on that side (a fully-async
    viewer appears in both). The default ``obs_specs`` is the standard
    two-agent shape: 'A' requires obs1+obs2, 'B' requires only obs2.
    """

    def _make(
        *,
        sync_actions: bool,
        sync_obs: bool,
        obs_specs: dict[str, ObservationSpec] | None = None,
        async_obs_agents: frozenset[str] | set[str] = frozenset(),
        async_action_agents: frozenset[str] | set[str] = frozenset(),
    ) -> AgentsConfig:
        specs: dict[str, ObservationSpec] = (
            {
                "A": [
                    {"topic": "obs1", "include_age": False},
                    {"topic": "obs2", "include_age": False},
                ],
                "B": [{"topic": "obs2", "include_age": False}],
            }
            if obs_specs is None
            else obs_specs
        )
        agents = {
            name: AgentConfig(
                obs_spec=spec,
                async_obs=name in async_obs_agents,
                async_actions=name in async_action_agents or not sync_actions,
            )
            for name, spec in specs.items()
        }
        return AgentsConfig(
            obs_barrier=sync_obs,
            env_agent_rpc_port=0,
            env_agent_server_name="test",
            agents=agents,
        )

    return _make

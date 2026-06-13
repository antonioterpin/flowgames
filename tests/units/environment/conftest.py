"""Conftest for FSM tests."""

from collections.abc import Callable

import pytest

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM


class DummyAgentConfig:
    """A dummy agent configuration."""

    def __init__(
        self,
        obs_spec: list[str],
        *,
        async_obs: bool = False,
        async_actions: bool = False,
    ) -> None:
        """A dummy agent config with an observation specification."""
        self.obs_spec = obs_spec
        self.async_obs = async_obs
        self.async_actions = async_actions


class DummyAgentsConfig:
    """Config with two agents with different observation requirements."""

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy agents config.

        ``sync_actions``/``sync_obs`` translate to the per-agent model:
        obs_barrier = sync_obs; each agent's async_actions = not sync_actions.
        """
        self.obs_barrier = sync_obs
        aa = not sync_actions
        self.agents = {
            "A": DummyAgentConfig(obs_spec=["obs1", "obs2"], async_actions=aa),
            "B": DummyAgentConfig(obs_spec=["obs2"], async_actions=aa),
        }


class DummyAgentsConfigNoObs:
    """Config with one agent that has no observation requirements."""

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy agents config."""
        self.obs_barrier = sync_obs
        aa = not sync_actions
        self.agents = {
            "A": DummyAgentConfig(obs_spec=[], async_actions=aa),
            "B": DummyAgentConfig(obs_spec=["obs1"], async_actions=aa),
        }


class DummyAgentsConfigAllNoObs:
    """Config with all agents that have no observation requirements."""

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy agents config."""
        self.obs_barrier = sync_obs
        aa = not sync_actions
        self.agents = {
            "A": DummyAgentConfig(obs_spec=[], async_actions=aa),
            "B": DummyAgentConfig(obs_spec=[], async_actions=aa),
        }


class DummyAgentsConfigWorstCase:
    """N_agents all subscribe to the same N_topics (worst-case)."""

    def __init__(
        self,
        *,
        sync_actions: bool,
        sync_obs: bool,
        n_agents: int,
        n_topics: int,
    ) -> None:
        """Initialize the dummy agents config."""
        self.obs_barrier = sync_obs
        aa = not sync_actions
        topics = [f"obs{i}" for i in range(n_topics)]
        self.agents = {
            f"A{i}": DummyAgentConfig(obs_spec=topics, async_actions=aa)
            for i in range(n_agents)
        }


class DummyAgentsConfigWithAsync:
    """One synchronized agent 'A' and one async agent 'V' (e.g. a viewer).

    The two require different obs topics so a test can drive 'A' to ready
    while 'V' is not, exercising the per-agent barrier subset.
    """

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy config with a sync and an async agent."""
        self.obs_barrier = sync_obs
        self.agents = {
            "A": DummyAgentConfig(
                obs_spec=["obs1"], async_actions=not sync_actions
            ),
            "V": DummyAgentConfig(
                obs_spec=["obs2"], async_obs=True, async_actions=True
            ),
        }


class DummyAgentsConfigAllAsync:
    """All agents async (e.g. a viewer-only run); no sync barrier members."""

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy config with only async agents."""
        self.obs_barrier = sync_obs
        self.agents = {
            "V1": DummyAgentConfig(
                obs_spec=["obs1"], async_obs=True, async_actions=True
            ),
            "V2": DummyAgentConfig(
                obs_spec=["obs2"], async_obs=True, async_actions=True
            ),
        }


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
def worst_case_cfg_factory() -> Callable:
    """Factory for worst-case FSM configs (parameterized by agents/topics)."""

    def make(
        *, sync_actions: bool, sync_obs: bool, n_agents: int, n_topics: int
    ) -> DummyAgentsConfigWorstCase:
        return DummyAgentsConfigWorstCase(
            sync_actions=sync_actions,
            sync_obs=sync_obs,
            n_agents=n_agents,
            n_topics=n_topics,
        )

    return make


@pytest.fixture
def async_async_cfg() -> DummyAgentsConfig:
    """Configuration with async actions and async observations."""
    return DummyAgentsConfig(sync_actions=False, sync_obs=False)


@pytest.fixture
def sync_actions_cfg() -> DummyAgentsConfig:
    """Configuration with sync actions and async observations."""
    return DummyAgentsConfig(sync_actions=True, sync_obs=False)


@pytest.fixture
def sync_obs_cfg() -> DummyAgentsConfig:
    """Configuration with async actions and sync observations."""
    return DummyAgentsConfig(sync_actions=False, sync_obs=True)


@pytest.fixture
def sync_sync_cfg() -> DummyAgentsConfig:
    """Configuration with sync actions and sync observations."""
    return DummyAgentsConfig(sync_actions=True, sync_obs=True)


@pytest.fixture
def sync_actions_with_async_cfg() -> DummyAgentsConfigWithAsync:
    """Sync actions; one sync agent 'A' and one async agent 'V'."""
    return DummyAgentsConfigWithAsync(sync_actions=True, sync_obs=False)


@pytest.fixture
def sync_obs_with_async_cfg() -> DummyAgentsConfigWithAsync:
    """Sync obs; one sync agent 'A' and one async agent 'V'."""
    return DummyAgentsConfigWithAsync(sync_actions=False, sync_obs=True)


@pytest.fixture
def sync_sync_all_async_cfg() -> DummyAgentsConfigAllAsync:
    """Sync actions and obs, but all agents are async (viewer-only run)."""
    return DummyAgentsConfigAllAsync(sync_actions=True, sync_obs=True)


@pytest.fixture
def sync_obs_no_obs_cfg() -> DummyAgentsConfigNoObs:
    """Configuration with one agent that has no observation requirements.

    async actions and sync observations.
    """
    return DummyAgentsConfigNoObs(sync_actions=False, sync_obs=True)


@pytest.fixture
def sync_sync_no_obs_cfg() -> DummyAgentsConfigNoObs:
    """Configuration with one agent that has no observation requirements.

    sync actions and sync observations.
    """
    return DummyAgentsConfigNoObs(sync_actions=True, sync_obs=True)


@pytest.fixture
def async_async_no_obs_cfg() -> DummyAgentsConfigNoObs:
    """Configuration with one agent that has no observation requirements."""
    return DummyAgentsConfigNoObs(sync_actions=False, sync_obs=False)


@pytest.fixture
def sync_sync_all_no_obs_cfg() -> DummyAgentsConfigAllNoObs:
    """Configuration with all agents that have no observation requirements.

    sync actions and sync observations.
    """
    return DummyAgentsConfigAllNoObs(sync_actions=True, sync_obs=True)


@pytest.fixture
def sync_obs_all_no_obs_cfg() -> DummyAgentsConfigAllNoObs:
    """Configuration with all agents that have no observation requirements.

    async actions and sync observations.
    """
    return DummyAgentsConfigAllNoObs(sync_actions=False, sync_obs=True)


@pytest.fixture
def sync_actions_all_no_obs_cfg() -> DummyAgentsConfigAllNoObs:
    """Configuration with all agents that have no observation requirements.

    sync actions and async observations.
    """
    return DummyAgentsConfigAllNoObs(sync_actions=True, sync_obs=False)


@pytest.fixture
def fsm(async_async_cfg: AgentsConfig) -> FlowGamesFSM:
    """A FSM initialized with async actions and async observations."""
    return FlowGamesFSM(async_async_cfg)

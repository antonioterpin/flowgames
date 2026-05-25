"""Conftest for FSM tests."""

from collections.abc import Callable

import pytest

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.types import FlowGamesCmd


class DummyAgentConfig:
    """A dummy agent configuration."""

    def __init__(self, obs_spec: list[str]) -> None:
        """A dummy agent config with only an observation specification."""
        self.obs_spec = obs_spec


class DummyAgentsConfig:
    """Config with two agents with different observation requirements."""

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy agents config."""
        self.sync_actions = sync_actions
        self.sync_obs = sync_obs
        self.agents = {
            "A": DummyAgentConfig(obs_spec=["obs1", "obs2"]),
            "B": DummyAgentConfig(obs_spec=["obs2"]),
        }


class DummyAgentsConfigNoObs:
    """Config with one agent that has no observation requirements."""

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy agents config."""
        self.sync_actions = sync_actions
        self.sync_obs = sync_obs
        self.agents = {
            "A": DummyAgentConfig(obs_spec=[]),
            "B": DummyAgentConfig(obs_spec=["obs1"]),
        }


class DummyAgentsConfigAllNoObs:
    """Config with all agents that have no observation requirements."""

    def __init__(self, *, sync_actions: bool, sync_obs: bool) -> None:
        """Initialize the dummy agents config."""
        self.sync_actions = sync_actions
        self.sync_obs = sync_obs
        self.agents = {
            "A": DummyAgentConfig(obs_spec=[]),
            "B": DummyAgentConfig(obs_spec=[]),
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
        self.sync_actions = sync_actions
        self.sync_obs = sync_obs
        topics = [f"obs{i}" for i in range(n_topics)]
        self.agents = {
            f"A{i}": DummyAgentConfig(obs_spec=topics) for i in range(n_agents)
        }


@pytest.fixture
def base_env_config() -> dict:
    """Base environment config common to all tests."""
    return {
        "env_node_name": "env",
        "command_topics": {
            "torque": "torque_cmd",
            "vision": "vision_cmd",
            "actuator": "actuator_cmd",
        },
        "reset_spec": [
            [
                ("torque", FlowGamesCmd(command="set_zero")),
                ("vision", FlowGamesCmd(command="reset_state")),
            ],
        ],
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

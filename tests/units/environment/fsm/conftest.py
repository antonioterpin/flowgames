"""Conftest for FSM tests."""

from collections.abc import Callable

import pytest

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import AgentPhase


@pytest.fixture
def fsm(make_agents_config: Callable[..., AgentsConfig]) -> FlowGamesFSM:
    """A FSM over the standard two-agent config, fully async."""
    return FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=False))


@pytest.fixture
def set_to_computing_action() -> Callable[[FlowGamesFSM, str], None]:
    """Force an agent into COMPUTING_ACTION and clear related bookkeeping."""

    def _set(fsm: FlowGamesFSM, agent_id: str) -> None:
        fsm._phase[agent_id] = AgentPhase.COMPUTING_ACTION
        fsm._obs_received[agent_id].clear()
        fsm._pending_actions[agent_id] = False
        fsm._obs_ready_agents[agent_id] = False

    return _set

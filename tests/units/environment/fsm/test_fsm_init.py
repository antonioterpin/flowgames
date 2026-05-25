"""Tests for FSM initialization."""

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import AgentPhase


def test_fsm_initializes_agents_in_computing_action(
    async_async_cfg: AgentsConfig,
) -> None:
    """Test that FSM initializes agents in WAITING_FOR_OBS phase."""
    fsm = FlowGamesFSM(async_async_cfg)
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"


def test_fsm_initializes_no_obs_agent_obs_available_async_obs(
    async_async_no_obs_cfg: AgentsConfig,
) -> None:
    """Agents with empty obs_spec start OBS_AVAILABLE in async-obs mode."""
    fsm = FlowGamesFSM(async_async_no_obs_cfg)
    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), "Agents with empty obs_spec should start in OBS_AVAILABLE when async-obs"
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"


def test_fsm_initializes_no_obs_agent_waiting_for_obs_sync_obs(
    sync_obs_no_obs_cfg: AgentsConfig,
) -> None:
    """Empty-obs agents start WAITING_FOR_OBS in sync-obs until release."""
    fsm = FlowGamesFSM(sync_obs_no_obs_cfg)
    assert fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS, (
        "Agents with empty obs_spec should start in WAITING_FOR_OBS "
        "until sync-obs barrier releases"
    )
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"


def test_fsm_initializes_all_no_obs_agents_obs_available_sync_obs(
    sync_sync_all_no_obs_cfg: AgentsConfig,
) -> None:
    """If all agents have empty obs_spec, sync-obs barrier releases at init."""
    fsm = FlowGamesFSM(sync_sync_all_no_obs_cfg)
    assert fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE, (
        "All agents have empty obs_spec so even in sync-obs they "
        "should start in OBS_AVAILABLE"
    )
    assert fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE, (
        "All agents have empty obs_spec so even in sync-obs they "
        "should start in OBS_AVAILABLE"
    )

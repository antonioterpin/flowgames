"""Tests for FSM initialization."""

from collections.abc import Callable

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import AgentPhase


def test_fsm_initializes_agents_in_waiting_for_obs(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """Test that FSM initializes agents in WAITING_FOR_OBS phase."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=False))
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"


def test_fsm_initializes_no_obs_agent_obs_available_async_obs(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """Agents with empty obs_spec start OBS_AVAILABLE in async-obs mode."""
    fsm = FlowGamesFSM(
        make_agents_config(
            sync_actions=False,
            sync_obs=False,
            obs_specs={"A": [], "B": [{"topic": "obs1", "include_age": False}]},
        )
    )
    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), "Agents with empty obs_spec should start in OBS_AVAILABLE when async-obs"
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"


def test_fsm_initializes_no_obs_agent_waiting_for_obs_sync_obs(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """Empty-obs agents start WAITING_FOR_OBS in sync-obs until release."""
    fsm = FlowGamesFSM(
        make_agents_config(
            sync_actions=False,
            sync_obs=True,
            obs_specs={"A": [], "B": [{"topic": "obs1", "include_age": False}]},
        )
    )
    assert fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS, (
        "Agents with empty obs_spec should start in WAITING_FOR_OBS "
        "until sync-obs barrier releases"
    )
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agents with obs_spec not empty should start in WAITING_FOR_OBS"


def test_fsm_initializes_all_no_obs_agents_obs_available_sync_obs(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """If all agents have empty obs_spec, sync-obs barrier releases at init."""
    fsm = FlowGamesFSM(
        make_agents_config(
            sync_actions=True, sync_obs=True, obs_specs={"A": [], "B": []}
        )
    )
    assert fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE, (
        "All agents have empty obs_spec so even in sync-obs they "
        "should start in OBS_AVAILABLE"
    )
    assert fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE, (
        "All agents have empty obs_spec so even in sync-obs they "
        "should start in OBS_AVAILABLE"
    )

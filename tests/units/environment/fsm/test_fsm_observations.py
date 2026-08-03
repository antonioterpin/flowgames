"""Tests for FSM observations."""

from collections.abc import Callable

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import (
    AgentPhase,
    FSMOutcomeType,
)


def test_partial_observation_does_nothing(fsm: FlowGamesFSM) -> None:
    """Receiving only part of the observation does not release it."""
    out = list(fsm.on_observation_received("obs1"))

    assert out == [], "Partial observation should not release any agent."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Agent A should remain WAITING_FOR_OBS until all required topics arrive."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agent B should remain WAITING_FOR_OBS until its required topic arrives."


def test_async_obs_releases_immediately(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """In async-obs mode, observation is released immediately upon receipt."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=False))

    out = list(fsm.on_observation_received("obs2"))

    assert (
        len(out) == 1
    ), "obs2 should release only agent B (it requires only obs2)."
    assert (
        out[0].type == FSMOutcomeType.RETURN_OBS
    ), "Async-obs should return RETURN_OBS when an agent becomes ready."
    assert out[0].agent_id == "B", "obs2 should make agent B ready first."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Agent A still requires obs1 and should remain WAITING_FOR_OBS."
    assert fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE, (
        "Agent B should transition to OBS_AVAILABLE immediately in "
        "async-obs mode."
    )


def test_sync_obs_waits_for_all(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """In sync-obs mode, observation is held until all agents are ready."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=True))

    out = list(fsm.on_observation_received("obs2"))

    assert out == [], (
        "In sync-obs mode, ready agents should not be released until "
        "all agents are ready."
    )
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Agent A still requires obs1 and should remain WAITING_FOR_OBS."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Agent B should remain WAITING_FOR_OBS until the sync barrier releases."


def test_sync_obs_releases_all(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """In sync-obs mode, observation is released when all agents are ready."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=True))

    fsm.on_observation_received("obs1")
    out = list(fsm.on_observation_received("obs2"))

    assert {o.agent_id for o in out} == {
        "A",
        "B",
    }, (
        "When the last required topic arrives, sync-obs should release "
        "all agents."
    )
    assert all(
        o.type == FSMOutcomeType.RETURN_OBS for o in out
    ), "Sync-obs release should emit RETURN_OBS outcomes."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), "After barrier release, agent A should be OBS_AVAILABLE."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
    ), "After barrier release, agent B should be OBS_AVAILABLE."


def test_sync_obs_with_empty_agent_releases_both_on_topic(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """In sync-obs mode, an empty-obs agent is released with others."""
    fsm = FlowGamesFSM(
        make_agents_config(
            sync_actions=False,
            sync_obs=True,
            obs_specs={"A": [], "B": ["obs1"]},
        )
    )

    out = list(fsm.on_observation_received("obs1"))

    assert {o.agent_id for o in out} == {
        "A",
        "B",
    }, (
        "When the only required topic arrives, sync-obs should release "
        "both agents (including empty-obs agent)."
    )
    assert all(
        o.type == FSMOutcomeType.RETURN_OBS for o in out
    ), "Sync-obs release should emit RETURN_OBS outcomes."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), "Empty-obs agent should become OBS_AVAILABLE when sync barrier releases."
    assert fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE, (
        "Non-empty obs agent should become OBS_AVAILABLE when sync "
        "barrier releases."
    )

"""Tests for the observation-side DENY branches of the FlowGames FSM.

Verifies that ``on_obs_consumed`` and ``on_obs_requested`` reject agents
whose phase is not OBS_AVAILABLE: before any observation arrives
(WAITING_FOR_OBS) and again right after a successful consumption
(COMPUTING_ACTION). The action-side DENY branches are covered by
``test_fsm_actions.py``.
"""

from collections.abc import Callable

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import (
    AgentPhase,
    FSMOutcomeType,
)


def _make_obs_available(fsm: FlowGamesFSM, agent_id: str = "B") -> None:
    """Drive agent B (requires only obs2) to the OBS_AVAILABLE phase."""
    fsm.on_observation_received("obs2")
    assert fsm.phase_of_agent(agent_id) == AgentPhase.OBS_AVAILABLE, (
        f"Test setup failed: agent {agent_id} should be OBS_AVAILABLE "
        f"after receiving its full obs spec."
    )


def test_on_obs_consumed_denies_while_waiting_for_obs(
    fsm: FlowGamesFSM,
) -> None:
    """on_obs_consumed denies an agent still waiting for observations."""
    outcome = fsm.on_obs_consumed("A")

    assert (
        outcome.type == FSMOutcomeType.DENY
    ), f"Consuming in WAITING_FOR_OBS must be denied, got {outcome.type}."
    assert outcome.agent_id == "A", (
        f"DENY outcome should name the offending agent, got "
        f"{outcome.agent_id}."
    )
    assert outcome.reason == "cannot consume observation", (
        f"DENY reason should explain the invalid consume, got "
        f"{outcome.reason!r}."
    )
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "A denied consume must not change the agent's phase."


def test_on_obs_consumed_denies_after_successful_consume(
    fsm: FlowGamesFSM,
) -> None:
    """on_obs_consumed denies a second consume of the same observation."""
    _make_obs_available(fsm, "B")
    first = fsm.on_obs_consumed("B")
    assert (
        first.type == FSMOutcomeType.NO_OP
    ), f"First consume in OBS_AVAILABLE should succeed, got {first.type}."

    second = fsm.on_obs_consumed("B")

    assert second.type == FSMOutcomeType.DENY, (
        f"Consuming twice must be denied (phase is COMPUTING_ACTION), "
        f"got {second.type}."
    )
    assert second.reason == "cannot consume observation", (
        f"DENY reason should explain the invalid consume, got "
        f"{second.reason!r}."
    )
    assert (
        fsm.phase_of_agent("B") == AgentPhase.COMPUTING_ACTION
    ), "A denied consume must leave the agent in COMPUTING_ACTION."


def test_on_obs_requested_denies_while_waiting_for_obs(
    fsm: FlowGamesFSM,
) -> None:
    """on_obs_requested denies an agent whose observation is not ready."""
    outcome = fsm.on_obs_requested("A")

    assert outcome.type == FSMOutcomeType.DENY, (
        f"Requesting obs in WAITING_FOR_OBS must be denied, got "
        f"{outcome.type}."
    )
    assert outcome.agent_id == "A", (
        f"DENY outcome should name the requesting agent, got "
        f"{outcome.agent_id}."
    )
    assert outcome.reason == "observation not available", (
        f"DENY reason should say the observation is unavailable, got "
        f"{outcome.reason!r}."
    )
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "A denied request must not change the agent's phase."


def test_on_obs_requested_denies_after_consume(fsm: FlowGamesFSM) -> None:
    """on_obs_requested denies once the observation has been consumed."""
    _make_obs_available(fsm, "B")
    fsm.on_obs_consumed("B")

    outcome = fsm.on_obs_requested("B")

    assert outcome.type == FSMOutcomeType.DENY, (
        f"Requesting obs in COMPUTING_ACTION must be denied, got "
        f"{outcome.type}."
    )
    assert outcome.reason == "observation not available", (
        f"DENY reason should say the observation is unavailable, got "
        f"{outcome.reason!r}."
    )


def test_on_obs_requested_returns_obs_when_available(
    fsm: FlowGamesFSM,
) -> None:
    """on_obs_requested returns the observation in OBS_AVAILABLE phase."""
    _make_obs_available(fsm, "B")

    outcome = fsm.on_obs_requested("B")

    assert outcome.type == FSMOutcomeType.RETURN_OBS, (
        f"Requesting obs in OBS_AVAILABLE should succeed, got "
        f"{outcome.type}."
    )
    assert (
        outcome.complete is True
    ), "Sync agents only reach OBS_AVAILABLE with a complete delivery."
    assert outcome.fresh == (
        "obs2",
    ), f"The full spec should be reported as fresh, got {outcome.fresh}."


def test_sync_obs_barrier_denies_partial_readiness(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """With the obs barrier, a ready agent is still denied until release."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=True))
    # B's full spec (obs2) arrived, but A still misses obs1: barrier holds.
    fsm.on_observation_received("obs2")

    outcome = fsm.on_obs_requested("B")

    assert outcome.type == FSMOutcomeType.DENY, (
        f"The obs barrier must deny B until all agents are ready, got "
        f"{outcome.type}."
    )
    assert outcome.reason == "observation not available", (
        f"DENY reason should say the observation is unavailable, got "
        f"{outcome.reason!r}."
    )

"""Tests for FSM actions."""

from collections.abc import Callable

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import (
    AgentPhase,
    FSMOutcomeType,
)


def test_async_action_applies_immediately(
    make_agents_config: Callable[..., AgentsConfig],
    set_to_computing_action: Callable[[FlowGamesFSM, str], None],
) -> None:
    """In async-actions mode, action is applied immediately upon receipt."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=False))
    set_to_computing_action(fsm, "A")

    out = fsm.on_action_received("A")

    assert len(out) == 1, "Async-actions should emit exactly one outcome."
    assert (
        out[0].type == FSMOutcomeType.APPLY_ACTION
    ), "Async-actions should request immediate application."
    assert (
        out[0].agent_id == "A"
    ), "Async-actions should apply the submitting agent."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.ACTION_SUBMITTED
    ), "Submitting an action should move the agent to ACTION_SUBMITTED."


def test_sync_actions_wait_for_all(
    make_agents_config: Callable[..., AgentsConfig],
    set_to_computing_action: Callable[[FlowGamesFSM, str], None],
) -> None:
    """In sync-actions mode, action is held until all agents have submitted."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=True, sync_obs=False))
    set_to_computing_action(fsm, "A")
    set_to_computing_action(fsm, "B")

    out = fsm.on_action_received("A")

    assert len(out) == 1, "Sync-actions wait should emit exactly one outcome."
    assert (
        out[0].type == FSMOutcomeType.NO_OP
    ), "In sync-actions mode, the first submission should not release actions."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.ACTION_SUBMITTED
    ), "Submitting an action should move A to ACTION_SUBMITTED."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.COMPUTING_ACTION
    ), "B should remain in COMPUTING_ACTION until it submits its action."


def test_sync_actions_release_on_last(
    make_agents_config: Callable[..., AgentsConfig],
    set_to_computing_action: Callable[[FlowGamesFSM, str], None],
) -> None:
    """In sync-actions mode, actions release when the last agent submits."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=True, sync_obs=False))
    set_to_computing_action(fsm, "A")
    set_to_computing_action(fsm, "B")

    out_a = fsm.on_action_received("A")
    out_b = fsm.on_action_received("B")

    assert (
        len(out_a) == 1
    ), "First submit in sync-actions should emit exactly one outcome."
    assert (
        out_a[0].type == FSMOutcomeType.NO_OP
    ), "First submit in sync-actions should not release actions."

    assert len(out_b) == 2, (
        "Last submit in sync-actions should release one APPLY_ACTION "
        "outcome per agent."
    )
    assert all(
        o.type == FSMOutcomeType.APPLY_ACTION for o in out_b
    ), "Last submit in sync-actions should release APPLY_ACTION outcomes."
    assert {o.agent_id for o in out_b} == {
        "A",
        "B",
    }, "Sync-actions release should include APPLY_ACTION for both agents."

    assert (
        fsm.phase_of_agent("A") == AgentPhase.ACTION_SUBMITTED
    ), "A should be ACTION_SUBMITTED until its action is applied."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.ACTION_SUBMITTED
    ), "B should be ACTION_SUBMITTED until its action is applied."


def test_double_action_denied(
    make_agents_config: Callable[..., AgentsConfig],
    set_to_computing_action: Callable[[FlowGamesFSM, str], None],
) -> None:
    """An agent cannot submit a second action before the first is applied."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=False))
    set_to_computing_action(fsm, "A")

    fsm.on_action_received("A")
    out = fsm.on_action_received("A")

    assert (
        len(out) == 1
    ), "Invalid action submission should return a single DENY outcome."
    assert (
        out[0].type == FSMOutcomeType.DENY
    ), "Submitting a second action without applying the first should be denied."
    assert (
        out[0].reason == "action not allowed in current phase"
    ), "DENY reason should match the invalid-phase error."


def test_action_applied_advances_agent(
    make_agents_config: Callable[..., AgentsConfig],
    set_to_computing_action: Callable[[FlowGamesFSM, str], None],
) -> None:
    """After an action is applied, the agent waits for observation."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=False))
    set_to_computing_action(fsm, "A")

    out = fsm.on_action_received("A")

    assert len(out) == 1, "Async-actions should emit exactly one outcome."
    assert (
        out[0].type == FSMOutcomeType.APPLY_ACTION
    ), "Async-actions should request immediate application."

    applied = fsm.on_action_applied("A")
    assert (
        applied.type == FSMOutcomeType.NO_OP
    ), "Applying a pending action should be accepted."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "After applying an action, the agent should be in WAITING_FOR_OBS."


def test_action_applied_without_pending_is_denied(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """Calling on_action_applied without a pending action is denied."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=False, sync_obs=False))

    out = fsm.on_action_applied("A")

    assert (
        out.type == FSMOutcomeType.DENY
    ), "Applying an action when none is pending should be denied."
    assert (
        out.reason == "no pending action to apply"
    ), "DENY reason should indicate there was no pending action."

"""Tests for full FSM cycles."""

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import (
    FlowGamesFSM,
    FSMOutcomeType,
)
from flowgames.environment.finite_state_machine.types import AgentPhase


def test_full_async_cycle(async_async_cfg: AgentsConfig) -> None:
    """Test a full cycle in full async configuration."""
    fsm = FlowGamesFSM(async_async_cfg)

    # initial state
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Init should start in WAITING_FOR_OBS."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Init should start in WAITING_FOR_OBS."

    # obs arrival (async obs)
    out1 = list(fsm.on_observation_received("obs2"))
    assert len(out1) == 1, "obs2 should release exactly one agent (B)."
    assert (
        out1[0].type == FSMOutcomeType.RETURN_OBS
    ), "Released agent must be RETURN_OBS."
    assert out1[0].agent_id == "B", "obs2 should release agent B."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "A should still be WAITING_FOR_OBS after obs2, needs obs1."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
    ), "B should be OBS_AVAILABLE after obs2."

    out2 = list(fsm.on_observation_received("obs1"))
    assert (
        len(out2) == 1
    ), "obs1 should release exactly one agent (A) after obs2 already arrived."
    assert (
        out2[0].type == FSMOutcomeType.RETURN_OBS
    ), "Released agent must be RETURN_OBS."
    assert out2[0].agent_id == "A", "obs1 should complete A and release it."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), "A should be OBS_AVAILABLE after obs1+obs2."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
    ), "B should still be OBS_AVAILABLE."

    # obs consumption
    out3 = fsm.on_obs_requested("A")
    assert (
        out3.type == FSMOutcomeType.RETURN_OBS
    ), "A should be allowed to request obs in OBS_AVAILABLE."
    out4 = fsm.on_obs_consumed("A")
    assert out4.type == FSMOutcomeType.NO_OP, "A should be able to consume obs."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.COMPUTING_ACTION
    ), "A should move to COMPUTING_ACTION after consuming obs."

    out5 = fsm.on_obs_requested("B")
    assert (
        out5.type == FSMOutcomeType.RETURN_OBS
    ), "B should be allowed to request obs in OBS_AVAILABLE."
    out6 = fsm.on_obs_consumed("B")
    assert out6.type == FSMOutcomeType.NO_OP, "B should be able to consume obs."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.COMPUTING_ACTION
    ), "B should move to COMPUTING_ACTION after consuming obs."

    # action (async actions)
    out7 = fsm.on_action_received("A")
    assert len(out7) == 1, "Async-actions should return one outcome."
    assert (
        out7[0].type == FSMOutcomeType.APPLY_ACTION
    ), "Async-actions should request APPLY_ACTION."
    assert out7[0].agent_id == "A", "Async-actions should apply only A."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.ACTION_SUBMITTED
    ), "A should be ACTION_SUBMITTED after submitting."

    out8 = fsm.on_action_applied("A")
    assert (
        out8.type == FSMOutcomeType.NO_OP
    ), "on_action_applied(A) should succeed."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "A should be WAITING_FOR_OBS after action applied."

    out9 = fsm.on_action_received("B")
    assert len(out9) == 1, "Async-actions should return one outcome."
    assert (
        out9[0].type == FSMOutcomeType.APPLY_ACTION
    ), "Async-actions should request APPLY_ACTION."
    assert out9[0].agent_id == "B", "Async-actions should apply only B."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.ACTION_SUBMITTED
    ), "B should be ACTION_SUBMITTED after submitting."

    out10 = fsm.on_action_applied("B")
    assert (
        out10.type == FSMOutcomeType.NO_OP
    ), "on_action_applied(B) should succeed."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "B should be WAITING_FOR_OBS after action applied."


def test_full_sync_actions_cycle(sync_actions_cfg: AgentsConfig) -> None:
    """Test full cycle with sync actions and async observations."""
    fsm = FlowGamesFSM(sync_actions_cfg)

    # initial state
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Init should start in WAITING_FOR_OBS."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Init should start in WAITING_FOR_OBS."

    # obs arrival (async obs)
    out1 = list(fsm.on_observation_received("obs1"))
    assert out1 == [], "obs1 alone should not release anyone."
    out2 = list(fsm.on_observation_received("obs2"))
    assert {o.agent_id for o in out2} == {
        "A",
        "B",
    }, "obs2 should release both agents after obs1."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), "A should be OBS_AVAILABLE."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
    ), "B should be OBS_AVAILABLE."

    # obs consumption
    out3 = fsm.on_obs_requested("A")
    assert (
        out3.type == FSMOutcomeType.RETURN_OBS
    ), "A should be allowed to request obs."
    out4 = fsm.on_obs_consumed("A")
    assert out4.type == FSMOutcomeType.NO_OP, "A should be able to consume obs."
    out5 = fsm.on_obs_requested("B")
    assert (
        out5.type == FSMOutcomeType.RETURN_OBS
    ), "B should be allowed to request obs."
    out6 = fsm.on_obs_consumed("B")
    assert out6.type == FSMOutcomeType.NO_OP, "B should be able to consume obs."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.COMPUTING_ACTION
    ), "A should be COMPUTING_ACTION after consuming obs."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.COMPUTING_ACTION
    ), "B should be COMPUTING_ACTION after consuming obs."

    # actions (sync)
    out7 = fsm.on_action_received("A")
    assert len(out7) == 1, "First sync-action submit should return one outcome."
    assert (
        out7[0].type == FSMOutcomeType.NO_OP
    ), "In sync-actions, first submit should be NO_OP."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.ACTION_SUBMITTED
    ), "A should be ACTION_SUBMITTED."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.COMPUTING_ACTION
    ), "B should still be COMPUTING_ACTION."

    out8 = fsm.on_action_received("B")
    assert (
        len(out8) == 2
    ), "Last sync-action submit should return one APPLY_ACTION per agent."
    assert {o.agent_id for o in out8} == {
        "A",
        "B",
    }, "Sync-action release should include both agents."
    assert all(
        o.type == FSMOutcomeType.APPLY_ACTION for o in out8
    ), "Outcomes should be APPLY_ACTION."

    out9 = fsm.on_action_applied("A")
    assert (
        out9.type == FSMOutcomeType.NO_OP
    ), "on_action_applied(A) should succeed."
    out10 = fsm.on_action_applied("B")
    assert (
        out10.type == FSMOutcomeType.NO_OP
    ), "on_action_applied(B) should succeed."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "A should be WAITING_FOR_OBS after action applied."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "B should be WAITING_FOR_OBS after action applied."


def test_full_sync_obs_cycle(sync_obs_cfg: AgentsConfig) -> None:
    """Test full cycle with async actions and sync observations."""
    fsm = FlowGamesFSM(sync_obs_cfg)

    # initial state
    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "Init should start in WAITING_FOR_OBS."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "Init should start in WAITING_FOR_OBS."

    # obs arrival (sync obs)
    out1 = list(fsm.on_observation_received("obs1"))
    assert out1 == [], "In sync-obs, obs1 alone should not release anyone."
    out2 = list(fsm.on_observation_received("obs2"))
    assert {o.agent_id for o in out2} == {
        "A",
        "B",
    }, "In sync-obs, barrier should release both agents."
    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), "A should be OBS_AVAILABLE after barrier."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
    ), "B should be OBS_AVAILABLE after barrier."

    # obs consumption
    out3 = fsm.on_obs_requested("A")
    assert (
        out3.type == FSMOutcomeType.RETURN_OBS
    ), "A should be allowed to request obs."
    out4 = fsm.on_obs_consumed("A")
    assert out4.type == FSMOutcomeType.NO_OP, "A should be able to consume obs."
    out5 = fsm.on_obs_requested("B")
    assert (
        out5.type == FSMOutcomeType.RETURN_OBS
    ), "B should be allowed to request obs."
    out6 = fsm.on_obs_consumed("B")
    assert out6.type == FSMOutcomeType.NO_OP, "B should be able to consume obs."

    # actions (async)
    out7 = fsm.on_action_received("A")
    assert len(out7) == 1, "Async-actions should return one outcome."
    assert (
        out7[0].type == FSMOutcomeType.APPLY_ACTION
    ), "Async-actions should request APPLY_ACTION."
    out8 = fsm.on_action_received("B")
    assert len(out8) == 1, "Async-actions should return one outcome."
    assert (
        out8[0].type == FSMOutcomeType.APPLY_ACTION
    ), "Async-actions should request APPLY_ACTION."

    out9 = fsm.on_action_applied("A")
    assert (
        out9.type == FSMOutcomeType.NO_OP
    ), "on_action_applied(A) should succeed."
    out10 = fsm.on_action_applied("B")
    assert (
        out10.type == FSMOutcomeType.NO_OP
    ), "on_action_applied(B) should succeed."

    assert (
        fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
    ), "A should be WAITING_FOR_OBS after action applied."
    assert (
        fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
    ), "B should be WAITING_FOR_OBS after action applied."

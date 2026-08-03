"""Tests for per-agent async obs/actions in the FSM.

An agent can be async on observations (reads whatever is available; each poll
reports ``complete`` plus the per-topic 3-state freshness — ``fresh`` /
``pending`` — via ``on_obs_requested``) and/or async on actions (excluded
from the sync action barrier; its actions apply immediately). These tests use a
sync agent 'A' and an async agent 'V' requiring *different* obs topics, so
driving only 'A' to ready distinguishes the per-agent barrier subsets from the
old all-agents check.
"""

from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import (
    AgentPhase,
    FSMOutcomeType,
)


def _agents_config(
    agents: dict[str, AgentConfig], *, obs_barrier: bool = True
) -> AgentsConfig:
    """Build the minimal supported configuration needed by the FSM."""
    return AgentsConfig(
        obs_barrier=obs_barrier,
        env_agent_rpc_port=0,
        env_agent_server_name="test",
        agents=agents,
    )


def _set_to_computing_action(fsm: FlowGamesFSM, agent_id: str) -> None:
    """Force the agent into COMPUTING_ACTION and clear related bookkeeping."""
    fsm._phase[agent_id] = AgentPhase.COMPUTING_ACTION
    fsm._obs_received[agent_id].clear()
    fsm._pending_actions[agent_id] = False
    fsm._obs_ready_agents[agent_id] = False


def test_async_agent_excluded_from_both_barrier_subsets(
    sync_actions_with_async_cfg,
) -> None:
    """A fully-async agent is absent from both barrier subsets."""
    fsm = FlowGamesFSM(sync_actions_with_async_cfg)
    assert fsm._obs_sync_agent_ids == ("A",)
    assert fsm._action_sync_agent_ids == ("A",)
    assert "V" in fsm._agent_ids, "The async agent must still be tracked."


def test_async_split_flags_select_their_barrier() -> None:
    """async_obs / async_actions exclude only the matching barrier."""
    cfg = _agents_config(
        {
            "A": AgentConfig(obs_spec=["obs1"]),
            "V": AgentConfig(obs_spec=["obs2"], async_obs=True),
            "W": AgentConfig(obs_spec=["obs3"], async_actions=True),
        }
    )
    fsm = FlowGamesFSM(cfg)
    assert fsm._obs_sync_agent_ids == ("A", "W")
    assert fsm._action_sync_agent_ids == ("A", "V")


def test_sync_action_barrier_releases_without_async_agent(
    sync_actions_with_async_cfg,
) -> None:
    """Action barrier releases on the sync agent alone (async never acts)."""
    fsm = FlowGamesFSM(sync_actions_with_async_cfg)
    _set_to_computing_action(fsm, "A")
    # The async agent "V" never submits.

    out = fsm.on_action_received("A")

    assert [o.type for o in out] == [FSMOutcomeType.APPLY_ACTION]
    assert {o.agent_id for o in out} == {"A"}


def test_async_action_agent_applies_immediately_in_sync_mode() -> None:
    """An async-actions agent's action applies without the barrier."""
    cfg = _agents_config(
        {
            "A": AgentConfig(obs_spec=["obs1"]),
            "W": AgentConfig(obs_spec=["obs2"], async_actions=True),
        }
    )
    fsm = FlowGamesFSM(cfg)
    _set_to_computing_action(fsm, "W")

    out = fsm.on_action_received("W")

    assert [o.type for o in out] == [
        FSMOutcomeType.APPLY_ACTION
    ], "The async-actions agent must not wait for the sync agent."
    assert out[0].agent_id == "W"
    # The sync agent's own barrier is unaffected by W's submission.
    _set_to_computing_action(fsm, "A")
    out_a = fsm.on_action_received("A")
    assert [o.type for o in out_a] == [FSMOutcomeType.APPLY_ACTION]


def test_sync_obs_barrier_releases_without_async_agent(
    sync_obs_with_async_cfg,
) -> None:
    """Obs barrier releases for the sync agent; async obs need not arrive."""
    fsm = FlowGamesFSM(sync_obs_with_async_cfg)
    # "A" needs obs1, async "V" needs obs2. Only obs1 arrives.
    out = fsm.on_observation_received("obs1")

    assert fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    assert any(
        o.type == FSMOutcomeType.RETURN_OBS and o.agent_id == "A" for o in out
    )


def test_async_obs_agent_stays_out_of_phase_cycle(
    sync_actions_with_async_cfg,
) -> None:
    """The async-obs agent's phase never flips when its obs spec completes."""
    fsm = FlowGamesFSM(sync_actions_with_async_cfg)
    fsm.on_observation_received("obs2")  # V's full obs spec.
    assert fsm.phase_of_agent("V") == AgentPhase.WAITING_FOR_OBS, (
        "Async-obs agents are served via on_obs_requested freshness, not the "
        "phase cycle; flipping the phase would freeze their freshness tracking."
    )


def test_async_obs_three_state_freshness() -> None:
    """An async-obs agent needing {a, b} sees genuinely-new/old-but-new/old.

    Traces the canonical case: a partial poll on 'a', then the completing poll
    on 'a'+'b' where 'a' is pending (not stale), then a stale re-poll.
    """
    cfg = _agents_config(
        {"V": AgentConfig(obs_spec=["a", "b"], async_obs=True)}
    )
    fsm = FlowGamesFSM(cfg)

    # Poll 0: nothing has arrived; never denied, but incomplete and empty.
    out = fsm.on_obs_requested("V")
    assert out.type == FSMOutcomeType.RETURN_OBS, "Async obs is never denied."
    assert out.complete is False
    assert out.fresh == () and out.pending == ()

    # 'a' arrives. Poll 1: a is genuinely new, but b is missing -> incomplete.
    fsm.on_observation_received("a")
    out = fsm.on_obs_requested("V")
    assert out.complete is False
    assert out.fresh == ("a",)
    assert out.pending == ()

    # 'b' arrives. Poll 2: full package -> complete. 'a' was glimpsed in poll 1
    # so it is pending (NOT marked old); 'b' is genuinely new.
    fsm.on_observation_received("b")
    out = fsm.on_obs_requested("V")
    assert out.complete is True
    assert out.fresh == ("b",)
    assert out.pending == ("a",)

    # Poll 3: the complete delivery reset the baseline; nothing new arrived, so
    # both are stale carry-overs (genuinely old: neither new nor pending).
    out = fsm.on_obs_requested("V")
    assert out.complete is False
    assert out.fresh == () and out.pending == ()


def test_async_obs_rearrival_counts_as_new_again() -> None:
    """A fresh value un-marks 'seen' so a re-polled topic is new again.

    This is what lets a monitor count only ``new`` and still measure each
    topic's true update rate even when the package never completes.
    """
    cfg = _agents_config(
        {"V": AgentConfig(obs_spec=["a", "b"], async_obs=True)}
    )
    fsm = FlowGamesFSM(cfg)

    fsm.on_observation_received("a")
    assert fsm.on_obs_requested("V").fresh == ("a",)  # shown -> seen
    # No new value: a is now pending, not counted again.
    assert fsm.on_obs_requested("V").pending == ("a",)
    # A fresh value for 'a' arrives -> genuinely new again on the next poll.
    fsm.on_observation_received("a")
    out = fsm.on_obs_requested("V")
    assert out.fresh == ("a",)
    assert out.pending == ()


def test_sync_obs_request_reports_complete_full_set(sync_sync_cfg) -> None:
    """A sync agent's delivery is complete with the full set genuinely new."""
    fsm = FlowGamesFSM(sync_sync_cfg)
    fsm.on_observation_received("obs1")
    fsm.on_observation_received("obs2")  # releases the barrier
    out = fsm.on_obs_requested("A")
    assert out.type == FSMOutcomeType.RETURN_OBS
    assert out.complete is True
    assert out.fresh == ("obs1", "obs2")
    assert out.pending == ()


def test_all_async_run_has_empty_barrier_subsets(
    sync_sync_all_async_cfg,
) -> None:
    """All-async (viewer-only): both barrier subsets are empty, no blocking."""
    fsm = FlowGamesFSM(sync_sync_all_async_cfg)
    assert fsm._obs_sync_agent_ids == ()
    assert fsm._action_sync_agent_ids == ()
    # Async agents are served via on_obs_requested freshness, not the phase.
    fsm.on_observation_received("obs1")
    out = fsm.on_obs_requested("V1")
    assert out.complete is True  # V1's only topic is present
    assert out.fresh == ("obs1",)

"""Tests for per-agent async obs/actions in the FSM.

An agent can be async on observations (reads whatever is available; each poll
reports ``complete`` plus the per-topic 3-state freshness — ``fresh`` /
``pending`` — via ``on_obs_requested``) and/or async on actions (excluded
from the sync action barrier; its actions apply immediately). These tests use a
sync agent 'A' and an async agent 'V' requiring *different* obs topics, so
driving only 'A' to ready distinguishes the per-agent barrier subsets from the
old all-agents check.
"""

from collections.abc import Callable

import pytest

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import (
    AgentPhase,
    FSMOutcomeType,
)

# The sync-agent-plus-viewer obs shape: sync 'A' and fully-async 'V' need
# different topics, so driving only 'A' to ready exercises the per-agent
# barrier subsets.
_WITH_ASYNC_SPECS = {
    "A": [{"topic": "obs1", "include_age": False}],
    "V": [{"topic": "obs2", "include_age": False}],
}


@pytest.fixture
def sync_actions_with_async_cfg(
    make_agents_config: Callable[..., AgentsConfig],
) -> AgentsConfig:
    """Sync actions; one sync agent 'A' and one fully-async agent 'V'."""
    return make_agents_config(
        sync_actions=True,
        sync_obs=False,
        obs_specs=_WITH_ASYNC_SPECS,
        async_obs_agents={"V"},
        async_action_agents={"V"},
    )


def test_async_agent_excluded_from_both_barrier_subsets(
    sync_actions_with_async_cfg: AgentsConfig,
) -> None:
    """A fully-async agent is absent from both barrier subsets."""
    fsm = FlowGamesFSM(sync_actions_with_async_cfg)
    assert fsm._obs_sync_agent_ids == ("A",), (
        "A fully-async agent must not hold the obs barrier, got"
        f" {fsm._obs_sync_agent_ids}"
    )
    assert fsm._action_sync_agent_ids == ("A",), (
        "A fully-async agent must not hold the action barrier, got"
        f" {fsm._action_sync_agent_ids}"
    )
    assert "V" in fsm._agent_ids, "The async agent must still be tracked."


def test_async_split_flags_select_their_barrier(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """async_obs / async_actions exclude only the matching barrier."""
    cfg = make_agents_config(
        sync_actions=True,
        sync_obs=True,
        obs_specs={
            "A": [{"topic": "obs1", "include_age": False}],
            "V": [{"topic": "obs2", "include_age": False}],
            "W": [{"topic": "obs3", "include_age": False}],
        },
        async_obs_agents={"V"},
        async_action_agents={"W"},
    )
    fsm = FlowGamesFSM(cfg)
    assert fsm._obs_sync_agent_ids == (
        "A",
        "W",
    ), (
        "Only async_obs may leave the obs barrier, got"
        f" {fsm._obs_sync_agent_ids}"
    )
    assert fsm._action_sync_agent_ids == (
        "A",
        "V",
    ), (
        "Only async_actions may leave the action barrier, got"
        f" {fsm._action_sync_agent_ids}"
    )


def test_sync_action_barrier_releases_without_async_agent(
    sync_actions_with_async_cfg: AgentsConfig,
    set_to_computing_action: Callable[[FlowGamesFSM, str], None],
) -> None:
    """Action barrier releases on the sync agent alone (async never acts)."""
    fsm = FlowGamesFSM(sync_actions_with_async_cfg)
    set_to_computing_action(fsm, "A")
    # The async agent "V" never submits.

    out = fsm.on_action_received("A")

    assert [o.type for o in out] == [
        FSMOutcomeType.APPLY_ACTION
    ], f"The sync agent alone must release the action barrier, got {out}"
    assert {o.agent_id for o in out} == {
        "A"
    }, f"An async agent never acts, so only A may be released, got {out}"


def test_async_action_agent_applies_immediately_in_sync_mode(
    make_agents_config: Callable[..., AgentsConfig],
    set_to_computing_action: Callable[[FlowGamesFSM, str], None],
) -> None:
    """An async-actions agent's action applies without the barrier."""
    cfg = make_agents_config(
        sync_actions=True,
        sync_obs=True,
        obs_specs={
            "A": [{"topic": "obs1", "include_age": False}],
            "W": [{"topic": "obs2", "include_age": False}],
        },
        async_action_agents={"W"},
    )
    fsm = FlowGamesFSM(cfg)
    set_to_computing_action(fsm, "W")

    out = fsm.on_action_received("W")

    assert [o.type for o in out] == [
        FSMOutcomeType.APPLY_ACTION
    ], "The async-actions agent must not wait for the sync agent."
    assert (
        out[0].agent_id == "W"
    ), f"An async-actions agent must apply without the barrier, got {out}"
    # The sync agent's own barrier is unaffected by W's submission.
    set_to_computing_action(fsm, "A")
    out_a = fsm.on_action_received("A")
    assert [o.type for o in out_a] == [
        FSMOutcomeType.APPLY_ACTION
    ], f"The sync agent still releases on its own, got {out_a}"


def test_sync_obs_barrier_releases_without_async_agent(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """Obs barrier releases for the sync agent; async obs need not arrive."""
    fsm = FlowGamesFSM(
        make_agents_config(
            sync_actions=False,
            sync_obs=True,
            obs_specs=_WITH_ASYNC_SPECS,
            async_obs_agents={"V"},
            async_action_agents={"V"},
        )
    )
    # "A" needs obs1, async "V" needs obs2. Only obs1 arrives.
    out = fsm.on_observation_received("obs1")

    assert (
        fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
    ), f"The sync agent must reach OBS_AVAILABLE, got {fsm.phase_of_agent('A')}"
    assert any(
        o.type == FSMOutcomeType.RETURN_OBS and o.agent_id == "A" for o in out
    ), f"The obs barrier must release without the async agent, got {out}"


def test_async_obs_agent_stays_out_of_phase_cycle(
    sync_actions_with_async_cfg: AgentsConfig,
) -> None:
    """The async-obs agent's phase never flips when its obs spec completes."""
    fsm = FlowGamesFSM(sync_actions_with_async_cfg)
    fsm.on_observation_received("obs2")  # V's full obs spec.
    assert fsm.phase_of_agent("V") == AgentPhase.WAITING_FOR_OBS, (
        "Async-obs agents are served via on_obs_requested freshness, not the "
        "phase cycle; flipping the phase would freeze their freshness tracking."
    )


@pytest.mark.parametrize("reward_spec", [[], ["reward"]])
def test_async_obs_three_state_freshness(
    make_agents_config: Callable[..., AgentsConfig],
    reward_spec: list[str],
) -> None:
    """An async-obs agent needing {a, b} sees genuinely-new/old-but-new/old.

    Traces the canonical case: a partial poll on 'a', then the completing poll
    on 'a'+'b' where 'a' is pending (not stale), then a stale re-poll.
    """
    cfg = make_agents_config(
        sync_actions=True,
        sync_obs=True,
        obs_specs={
            "V": [
                {"topic": "a", "include_age": False},
                {"topic": "b", "include_age": False},
            ]
        },
        async_obs_agents={"V"},
    )
    cfg.agents["V"] = cfg.agents["V"].update(reward_spec=reward_spec)
    fsm = FlowGamesFSM(cfg)

    # Poll 0: nothing has arrived; never denied, but incomplete and empty.
    out = fsm.on_obs_requested("V")
    assert out.type == FSMOutcomeType.RETURN_OBS, "Async obs is never denied."
    assert out.complete is False, "No topic has arrived, so obs is partial."
    assert out.fresh == (), f"Nothing has arrived to be new, got {out.fresh}."
    assert out.pending == (), f"Nothing was glimpsed yet, got {out.pending}."

    # 'a' arrives. Poll 1: a is genuinely new, but b is missing -> incomplete.
    fsm.on_observation_received("a")
    out = fsm.on_obs_requested("V")
    assert (
        out.complete is False
    ), "One topic of {a, b} has arrived, so obs is still partial."
    assert out.fresh == (
        "a",
    ), f"The topic that just arrived is genuinely new, got {out.fresh}"
    assert (
        out.pending == ()
    ), f"Nothing was glimpsed in an earlier poll yet, got {out.pending}"

    # 'b' completes the obs spec; a required reward can still delay completion.
    # Topics glimpsed before completion remain pending until delivery.
    fsm.on_observation_received("b")
    if reward_spec:
        out = fsm.on_obs_requested("V")
        assert (
            out.type == FSMOutcomeType.RETURN_OBS
        ), "Missing reward must not deny an async observation poll."
        assert out.complete is False, "Full obs still needs the reward topic."
        assert out.fresh == ("b",), "The new observation remains fresh."
        assert out.pending == ("a",), "Previously glimpsed obs remains pending."
        fsm.on_observation_received("reward")

    out = fsm.on_obs_requested("V")
    assert (
        out.complete is True
    ), "All observation and reward requirements are now satisfied."
    assert out.fresh == (
        () if reward_spec else ("b",)
    ), f"Only unglimpsed observation topics are new, got {out.fresh}"
    assert out.pending == (("a", "b") if reward_spec else ("a",)), (
        "A topic glimpsed while incomplete is pending, not old, got"
        f" {out.pending}"
    )

    # Poll 3: the complete delivery reset the baseline; nothing new arrived, so
    # both are stale carry-overs (genuinely old: neither new nor pending).
    out = fsm.on_obs_requested("V")
    assert out.complete is False, "A consumed package leaves obs partial."
    assert out.fresh == (), f"Stale carry-overs are not new, got {out.fresh}."
    assert (
        out.pending == ()
    ), f"Stale carry-overs are not pending either, got {out.pending}."


def test_async_obs_rearrival_counts_as_new_again(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """A fresh value un-marks 'seen' so a re-polled topic is new again.

    This is what lets a monitor count only ``new`` and still measure each
    topic's true update rate even when the package never completes.
    """
    cfg = make_agents_config(
        sync_actions=True,
        sync_obs=True,
        obs_specs={
            "V": [
                {"topic": "a", "include_age": False},
                {"topic": "b", "include_age": False},
            ]
        },
        async_obs_agents={"V"},
    )
    fsm = FlowGamesFSM(cfg)

    fsm.on_observation_received("a")
    assert fsm.on_obs_requested("V").fresh == (
        "a",
    ), "The first poll shows the topic as new and marks it seen."
    # No new value: a is now pending, not counted again.
    assert fsm.on_obs_requested("V").pending == (
        "a",
    ), "A second poll with no arrival downgrades the topic to pending."
    # A fresh value for 'a' arrives -> genuinely new again on the next poll.
    fsm.on_observation_received("a")
    out = fsm.on_obs_requested("V")
    assert out.fresh == (
        "a",
    ), f"A re-arrival must un-mark seen and count as new again, got {out.fresh}"
    assert (
        out.pending == ()
    ), f"A re-arrived topic is new, not pending, got {out.pending}"


def test_sync_obs_request_reports_complete_full_set(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """A sync agent's delivery is complete with the full set genuinely new."""
    fsm = FlowGamesFSM(make_agents_config(sync_actions=True, sync_obs=True))
    fsm.on_observation_received("obs1")
    fsm.on_observation_received("obs2")  # releases the barrier
    out = fsm.on_obs_requested("A")
    assert (
        out.type == FSMOutcomeType.RETURN_OBS
    ), f"A released sync agent must be handed its obs, got {out.type}"
    assert (
        out.complete is True
    ), "A sync delivery only happens with the full set."
    assert out.fresh == (
        "obs1",
        "obs2",
    ), f"A sync delivery is genuinely new throughout, got {out.fresh}"
    assert (
        out.pending == ()
    ), f"A sync agent never glimpses a partial package, got {out.pending}"


def test_all_async_run_has_empty_barrier_subsets(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """All-async (viewer-only): both barrier subsets are empty, no blocking."""
    fsm = FlowGamesFSM(
        make_agents_config(
            sync_actions=True,
            sync_obs=True,
            obs_specs={
                "V1": [{"topic": "obs1", "include_age": False}],
                "V2": [{"topic": "obs2", "include_age": False}],
            },
            async_obs_agents={"V1", "V2"},
            async_action_agents={"V1", "V2"},
        )
    )
    assert fsm._obs_sync_agent_ids == (), (
        "An all-async run must have no obs barrier, got"
        f" {fsm._obs_sync_agent_ids}"
    )
    assert fsm._action_sync_agent_ids == (), (
        "An all-async run must have no action barrier, got"
        f" {fsm._action_sync_agent_ids}"
    )
    # Async agents are served via on_obs_requested freshness, not the phase.
    fsm.on_observation_received("obs1")
    out = fsm.on_obs_requested("V1")
    assert (
        out.complete is True
    ), "V1's only topic is present, so its package is complete."
    assert out.fresh == (
        "obs1",
    ), f"The arrived topic is genuinely new, got {out.fresh}"


def test_async_obs_counts_survive_burst_coalescing(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """Cumulative arrival counts expose publishes that freshness coalesces.

    Two arrivals between polls collapse into one FRESH sample, so a
    monitor counting fresh polls under-measures a bursty topic's rate.
    The counts must tick once per arrival and
    survive the complete-delivery baseline reset.
    """
    cfg = make_agents_config(
        sync_actions=True,
        sync_obs=True,
        obs_specs={
            "V": [
                {"topic": "a", "include_age": False},
                {"topic": "b", "include_age": False},
            ]
        },
        async_obs_agents={"V"},
    )
    fsm = FlowGamesFSM(cfg)

    out = fsm.on_obs_requested("V")
    assert out.obs_counts == (), "no arrivals yet -> empty counts"

    # A burst: two 'a' arrivals inside one poll gap.
    fsm.on_observation_received("a")
    fsm.on_observation_received("a")
    out = fsm.on_obs_requested("V")
    assert out.fresh == ("a",), "the burst coalesces into one fresh sample"
    assert out.obs_counts == (
        ("a", 2),
    ), "the counts must record every arrival, not every fresh poll"

    # Complete delivery: the freshness baseline resets, the counts do not
    # (rates are measured from deltas, so the total must keep growing).
    fsm.on_observation_received("b")
    out = fsm.on_obs_requested("V")
    assert out.complete is True, "a+b is the full spec"
    assert out.obs_counts == (
        ("a", 2),
        ("b", 1),
    ), "counts must be cumulative per topic"
    out = fsm.on_obs_requested("V")
    assert out.obs_counts == (
        ("a", 2),
        ("b", 1),
    ), "a complete delivery must not reset the cumulative counts"

    # A sync agent's outcome carries no counts (they gate on the barrier).
    sync_cfg = make_agents_config(sync_actions=True, sync_obs=True)
    sync_fsm = FlowGamesFSM(sync_cfg)
    sync_fsm.on_observation_received("obs1")
    sync_fsm.on_observation_received("obs2")
    assert (
        sync_fsm.on_obs_requested("A").obs_counts is None
    ), "sync agents must not carry arrival counts"


def test_async_obs_counts_survive_episode_reset(
    make_agents_config: Callable[..., AgentsConfig],
) -> None:
    """fsm.reset() (a new episode) must not rewind the arrival counters.

    The counters are cumulative for the FSM's lifetime: a monitor measures
    rates from deltas, so a rewind would read as a negative rate at every
    episode transition.
    """
    cfg = make_agents_config(
        sync_actions=True,
        sync_obs=True,
        obs_specs={"V": [{"topic": "a", "include_age": False}]},
        async_obs_agents={"V"},
    )
    fsm = FlowGamesFSM(cfg)
    fsm.on_observation_received("a")
    fsm.on_observation_received("a")

    fsm.reset()
    fsm.on_observation_received("a")

    assert fsm.on_obs_requested("V").obs_counts == (
        ("a", 3),
    ), "an episode reset must not rewind the cumulative counts"

"""Tests for FSM observations."""

from collections.abc import Callable

import pytest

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
            obs_specs={"A": [], "B": [{"topic": "obs1", "include_age": False}]},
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


@pytest.mark.parametrize("sync_obs", [False, True])
@pytest.mark.parametrize("reward_spec", [[], ["reward"]])
def test_reward_requirement_gates_observation_release(
    make_agents_config: Callable[..., AgentsConfig],
    sync_obs: bool,
    reward_spec: list[str],
) -> None:
    """Only the barrier holds peers while an agent awaits its reward topic."""
    cfg = make_agents_config(
        sync_actions=False,
        sync_obs=sync_obs,
        obs_specs={
            "A": [{"topic": "obs", "include_age": False}],
            "B": [{"topic": "obs", "include_age": False}],
        },
    )
    cfg.agents["A"] = cfg.agents["A"].update(reward_spec=reward_spec)
    fsm = FlowGamesFSM(cfg)

    out = fsm.on_observation_received("obs")
    expected = set() if reward_spec and sync_obs else {"B"}
    if not reward_spec:
        expected = {"A", "B"}
    assert {
        o.agent_id for o in out
    } == expected, (
        "Only reward-ready agents may release, subject to the obs barrier."
    )
    assert all(
        o.type == FSMOutcomeType.RETURN_OBS for o in out
    ), "Ready agents must receive observation outcomes."
    request = fsm.on_obs_requested("A")
    assert request.type == (
        FSMOutcomeType.DENY if reward_spec else FSMOutcomeType.RETURN_OBS
    ), "An empty reward spec must preserve observation-only readiness."
    if reward_spec:
        assert (
            fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
        ), "All observation topics alone cannot satisfy a reward requirement."
        out = fsm.on_observation_received("reward")
        assert {o.agent_id for o in out} == (
            {"A", "B"} if sync_obs else {"A"}
        ), "Reward arrival must release the agent or the whole barrier."
        request = fsm.on_obs_requested("A")
    assert request.complete is True, "The delivered observation is complete."
    assert request.fresh == ("obs",), "Freshness contains only obs topics."


@pytest.mark.parametrize(
    ("sync_obs", "async_obs"),
    [(False, False), (True, False), (True, True)],
    ids=["independent", "barrier", "async-poll"],
)
def test_reward_readiness_lasts_until_episode_reset(
    make_agents_config: Callable[..., AgentsConfig],
    sync_obs: bool,
    async_obs: bool,
) -> None:
    """Reward measurements survive observation cycles but not episode reset."""
    cfg = make_agents_config(
        sync_actions=False,
        sync_obs=sync_obs,
        obs_specs={"A": [{"topic": "obs", "include_age": False}]},
        async_obs_agents={"A"} if async_obs else set(),
    )
    cfg.agents["A"] = cfg.agents["A"].update(reward_spec=["reward"])
    fsm = FlowGamesFSM(cfg)
    fsm.on_observation_received("reward")

    for _ in range(2):
        fsm.on_observation_received("obs")
        out = fsm.on_obs_requested("A")
        assert (
            out.type == FSMOutcomeType.RETURN_OBS
        ), "A reward received earlier in the episode must allow delivery."
        assert out.complete is True, "Later cycles need no fresh reward."
        if not async_obs:
            assert (
                fsm.on_obs_consumed("A").type == FSMOutcomeType.NO_OP
            ), "Consumption must enter the action phase."
            assert fsm.on_action_received("A")[0].type == (
                FSMOutcomeType.APPLY_ACTION
            ), "The action must be accepted before the next cycle."
            assert (
                fsm.on_action_applied("A").type == FSMOutcomeType.NO_OP
            ), "Applying the action must start a new observation cycle."

    fsm.reset()
    fsm.on_observation_received("obs")
    out = fsm.on_obs_requested("A")
    if async_obs:
        assert out.type == FSMOutcomeType.RETURN_OBS, "Async polls are allowed."
        assert out.complete is False, "The new episode needs its own reward."
    else:
        assert (
            out.type == FSMOutcomeType.DENY
        ), "The previous episode's reward must no longer satisfy readiness."
    fsm.on_observation_received("reward")
    out = fsm.on_obs_requested("A")
    assert out.type == FSMOutcomeType.RETURN_OBS, "New reward allows delivery."
    assert out.complete is True, "New reward completes the observation."

"""Tests for full FSM cycles.

One parametrized script covers the three sync/async modes: the same
init -> obs -> consume -> act cycle runs in each, with the per-topic
release sets and the action-barrier behavior being what distinguishes the
modes.
"""

from collections.abc import Callable

import pytest

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import (
    FlowGamesFSM,
    FSMOutcomeType,
)
from flowgames.environment.finite_state_machine.types import AgentPhase


@pytest.mark.parametrize(
    ("sync_actions", "sync_obs", "obs_order", "released_per_obs"),
    [
        # Async obs: obs2 completes B alone, obs1 then completes A.
        pytest.param(
            False, False, ("obs2", "obs1"), ({"B"}, {"A"}), id="async-async"
        ),
        # Async obs, but obs1 completes nobody; obs2 completes both at once.
        pytest.param(
            True, False, ("obs1", "obs2"), (set(), {"A", "B"}), id="sync-act"
        ),
        # Sync obs: the barrier holds everyone until the full set arrived.
        pytest.param(
            False, True, ("obs1", "obs2"), (set(), {"A", "B"}), id="sync-obs"
        ),
    ],
)
def test_full_cycle(
    make_agents_config: Callable[..., AgentsConfig],
    sync_actions: bool,
    sync_obs: bool,
    obs_order: tuple[str, ...],
    released_per_obs: tuple[set[str], ...],
) -> None:
    """A full init -> obs -> consume -> act cycle in the given mode."""
    fsm = FlowGamesFSM(
        make_agents_config(sync_actions=sync_actions, sync_obs=sync_obs)
    )

    # Initial state.
    for agent in ("A", "B"):
        assert (
            fsm.phase_of_agent(agent) == AgentPhase.WAITING_FOR_OBS
        ), "Init should start in WAITING_FOR_OBS."

    # Observation arrival: each topic releases exactly the expected agents,
    # and only released agents have flipped to OBS_AVAILABLE.
    released: set[str] = set()
    for topic, expected in zip(obs_order, released_per_obs, strict=True):
        out = list(fsm.on_observation_received(topic))
        released_now = {o.agent_id for o in out}
        assert released_now == expected, (
            f"{topic} should release exactly {sorted(expected)}, got "
            f"{sorted(released_now, key=str)}."
        )
        assert all(
            o.type == FSMOutcomeType.RETURN_OBS for o in out
        ), "Released agents must be RETURN_OBS."
        released |= expected
        for agent in ("A", "B"):
            want = (
                AgentPhase.OBS_AVAILABLE
                if agent in released
                else AgentPhase.WAITING_FOR_OBS
            )
            assert (
                fsm.phase_of_agent(agent) == want
            ), f"After {topic}, {agent} should be {want.name}."
    assert released == {
        "A",
        "B",
    }, "The full obs set must release both agents."

    # Observation consumption.
    for agent in ("A", "B"):
        assert (
            fsm.on_obs_requested(agent).type == FSMOutcomeType.RETURN_OBS
        ), f"{agent} should be allowed to request obs in OBS_AVAILABLE."
        assert (
            fsm.on_obs_consumed(agent).type == FSMOutcomeType.NO_OP
        ), f"{agent} should be able to consume obs."
        assert (
            fsm.phase_of_agent(agent) == AgentPhase.COMPUTING_ACTION
        ), f"{agent} should move to COMPUTING_ACTION after consuming obs."

    # Action submission and application.
    if sync_actions:
        out_a = fsm.on_action_received("A")
        assert [o.type for o in out_a] == [
            FSMOutcomeType.NO_OP
        ], "In sync-actions, first submit should be NO_OP."
        assert (
            fsm.phase_of_agent("A") == AgentPhase.ACTION_SUBMITTED
        ), "A should be ACTION_SUBMITTED."
        assert (
            fsm.phase_of_agent("B") == AgentPhase.COMPUTING_ACTION
        ), "B should still be COMPUTING_ACTION."

        out_b = fsm.on_action_received("B")
        assert {o.agent_id for o in out_b} == {
            "A",
            "B",
        }, "Last sync-action submit should release both agents."
        assert all(
            o.type == FSMOutcomeType.APPLY_ACTION for o in out_b
        ), "Outcomes should be APPLY_ACTION."
        for agent in ("A", "B"):
            assert (
                fsm.on_action_applied(agent).type == FSMOutcomeType.NO_OP
            ), f"on_action_applied({agent}) should succeed."
            assert (
                fsm.phase_of_agent(agent) == AgentPhase.WAITING_FOR_OBS
            ), f"{agent} should be WAITING_FOR_OBS after action applied."
    else:
        for agent in ("A", "B"):
            out = fsm.on_action_received(agent)
            assert [o.type for o in out] == [
                FSMOutcomeType.APPLY_ACTION
            ], "Async-actions should request APPLY_ACTION."
            assert (
                out[0].agent_id == agent
            ), f"Async-actions should apply only {agent}."
            assert (
                fsm.phase_of_agent(agent) == AgentPhase.ACTION_SUBMITTED
            ), f"{agent} should be ACTION_SUBMITTED after submitting."
            assert (
                fsm.on_action_applied(agent).type == FSMOutcomeType.NO_OP
            ), f"on_action_applied({agent}) should succeed."
            assert (
                fsm.phase_of_agent(agent) == AgentPhase.WAITING_FOR_OBS
            ), f"{agent} should be WAITING_FOR_OBS after action applied."

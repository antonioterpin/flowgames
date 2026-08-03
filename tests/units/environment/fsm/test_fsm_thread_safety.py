"""Thread-safety tests for the FSM."""

import sys
import threading
import time
from collections.abc import Callable, Generator

import pytest

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.lock_manager import (
    LockStrategies,
)
from flowgames.environment.finite_state_machine.types import (
    AgentPhase,
    FSMOutcomeType,
)


@pytest.fixture(autouse=True)
def _tiny_switch_interval() -> Generator[None, None, None]:
    """Lower the thread switch interval for the test, then restore it.

    A very low switch interval amplifies race conditions in these tests;
    restoring the saved value keeps the rest of the pytest session from
    running with a degraded interpreter scheduling interval.
    """
    original = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(original)


class YieldingDict(dict):
    """Dict that yields to the scheduler after writes (amplifies races)."""

    def __setitem__(self, k: object, v: object) -> None:
        """Set item and yield to the scheduler."""
        super().__setitem__(k, v)
        time.sleep(0)  # yield


class YieldingSet(set):
    """Set that yields to the scheduler after adds (amplifies races)."""

    def add(self, x: object) -> None:
        """Add item and yield to the scheduler."""
        super().add(x)
        time.sleep(0)  # yield

    def remove(self, x: object) -> None:
        """Remove item and yield to the scheduler."""
        super().remove(x)
        time.sleep(0)  # yield


@pytest.mark.parametrize("lock_strategy", ["global", "per_agent"])
def test_sync_actions_concurrent_barrier_releases_once(
    make_agents_config: Callable[..., AgentsConfig],
    lock_strategy: LockStrategies,
) -> None:
    """Sync-actions barrier releases exactly once under concurrency.

    Goal:
    - In sync_actions=True, when all agents submit, exactly one caller should
    observe
      the barrier completion and emit APPLY_ACTION outcomes (one per agent).
    - A missing lock can allow *two* threads to both observe the barrier
    completed and
      both return APPLY_ACTION (double release).

    Method:
    - Start both threads at the same time using `threading.Barrier` (like a
    race starting line).
    Each thread waits at the barrier, and only when all threads are ready they
    are released
    together, so `on_action_received()` is called concurrently.

    - Make race conditions easier to trigger by using "yielding" dict/set
    containers.
    These containers call a tiny `sleep(0)` after writes, which encourages the
    scheduler to
    switch to another thread in the middle of the FSM update. If the FSM is not
    properly
    locked, this increases the chance of hitting the bad interleaving (e.g.
    double barrier release).
    """
    cfg = make_agents_config(
        sync_actions=True, sync_obs=False, obs_specs={"A": [], "B": []}
    )
    fsm = FlowGamesFSM(cfg, lock_strategy=lock_strategy)

    # Amplify thread switches inside on_action_received without touching
    # production code.
    # This is done by replacing internal containers with versions that yield on
    # writes
    # (the autouse fixture already sets a very low thread switch interval).
    fsm._phase = YieldingDict(fsm._phase)
    fsm._pending_actions = YieldingDict(fsm._pending_actions)
    fsm._obs_ready_agents = YieldingDict(fsm._obs_ready_agents)

    # Prepare: both agents must be in COMPUTING_ACTION before they can submit
    # actions.
    for agent_id in ["A", "B"]:
        req = fsm.on_obs_requested(agent_id)
        assert (
            req.type == FSMOutcomeType.RETURN_OBS
        ), f"{agent_id} should request initial obs."
        consumed = fsm.on_obs_consumed(agent_id)
        assert (
            consumed.type == FSMOutcomeType.NO_OP
        ), f"{agent_id} should consume initial obs."
        assert (
            fsm.phase_of_agent(agent_id) == AgentPhase.COMPUTING_ACTION
        ), f"{agent_id} should be COMPUTING_ACTION before submitting."

    # Test: both agents submit actions concurrently.
    rounds = 500
    for r in range(rounds):
        start = threading.Barrier(2)
        results: dict[str, list] = {}
        errors: list[str] = []

        def worker(agent_id: str) -> None:
            try:
                start.wait(timeout=5)
                results[agent_id] = fsm.on_action_received(agent_id)
            except Exception as e:
                errors.append(f"Round {r}, {agent_id}: {e}")

        t1 = threading.Thread(target=worker, args=("A",))
        t2 = threading.Thread(target=worker, args=("B",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert errors == [], f"Round {r}: unexpected thread errors: {errors}"

        # Verify: exactly one barrier release (only one thread returns
        # APPLY_ACTION outcomes).
        winners = [
            agent_id
            for agent_id, outs in results.items()
            if any(o.type == FSMOutcomeType.APPLY_ACTION for o in outs)
        ]
        assert (
            len(winners) == 1
        ), f"Round {r}: expected 1 barrier release, got {winners}."

        winner_outs = results[winners[0]]
        apply_ids = {
            o.agent_id
            for o in winner_outs
            if o.type == FSMOutcomeType.APPLY_ACTION
        }
        assert apply_ids == {
            "A",
            "B",
        }, f"Round {r}: winner must release A and B, got {apply_ids}."

        # Advance FSM to next round using official events.
        out_a = fsm.on_action_applied("A")
        out_b = fsm.on_action_applied("B")
        assert (
            out_a.type == FSMOutcomeType.NO_OP
        ), f"Round {r}: on_action_applied(A) should succeed."
        assert (
            out_b.type == FSMOutcomeType.NO_OP
        ), f"Round {r}: on_action_applied(B) should succeed."

        assert (
            fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: A should be OBS_AVAILABLE."
        assert (
            fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: B should be OBS_AVAILABLE."

        req_a = fsm.on_obs_requested("A")
        con_a = fsm.on_obs_consumed("A")
        req_b = fsm.on_obs_requested("B")
        con_b = fsm.on_obs_consumed("B")
        assert (
            req_a.type == FSMOutcomeType.RETURN_OBS
        ), f"Round {r}: A should request obs."
        assert (
            req_b.type == FSMOutcomeType.RETURN_OBS
        ), f"Round {r}: B should request obs."
        assert (
            con_a.type == FSMOutcomeType.NO_OP
        ), f"Round {r}: A should consume obs."
        assert (
            con_b.type == FSMOutcomeType.NO_OP
        ), f"Round {r}: B should consume obs."


@pytest.mark.parametrize("lock_strategy", ["global", "per_agent"])
def test_sync_obs_concurrent_release_happens_once(
    make_agents_config: Callable[..., AgentsConfig],
    lock_strategy: LockStrategies,
) -> None:
    """Sync-obs barrier must be released exactly once under concurrent delivery.

    Goal:
    - With sync_obs=True, when the last required observation arrives, exactly
    one caller
      should trigger the "release all agents" transition and emit RETURN_OBS
      outcomes.
    - If the FSM is not properly locked, two threads can both observe the
    barrier as satisfied
      and both release (double release).

    Method:
    - Start both threads at the same time using `threading.Barrier` (like a
    race starting line).
      Each thread waits at the barrier, and only when all threads are ready
      they are released
      together, so `on_observation_received()` is called concurrently.

    - Make race conditions easier to trigger by using "yielding" dict/set
    containers.
      These containers call a tiny `sleep(0)` after writes, which encourages
      the scheduler to
      switch to another thread in the middle of the FSM update. If the FSM is
      not properly
      locked, this increases the chance of hitting the bad interleaving (e.g.
      double release).
    """
    cfg = make_agents_config(sync_actions=False, sync_obs=True)

    rounds = 200
    for r in range(rounds):
        fsm = FlowGamesFSM(cfg, lock_strategy=lock_strategy)

        # Amplify unlucky interleavings inside on_observation_received.
        fsm._phase = YieldingDict(fsm._phase)
        fsm._obs_ready_agents = YieldingDict(fsm._obs_ready_agents)
        fsm._obs_received = YieldingDict(fsm._obs_received)
        for agent_id in list(fsm._obs_received.keys()):
            fsm._obs_received[agent_id] = YieldingSet(
                fsm._obs_received[agent_id]
            )

        # Initial condition: both are WAITING_FOR_OBS.
        assert (
            fsm.phase_of_agent("A") == AgentPhase.WAITING_FOR_OBS
        ), f"Round {r}: A should start WAITING_FOR_OBS."
        assert (
            fsm.phase_of_agent("B") == AgentPhase.WAITING_FOR_OBS
        ), f"Round {r}: B should start WAITING_FOR_OBS."

        # Setup: deliver obs1 so A is "one topic away" from being ready.
        out_setup = list(fsm.on_observation_received("obs1"))
        assert (
            out_setup == []
        ), f"Round {r}: obs1 alone should not release in sync-obs."

        start = threading.Barrier(2)
        results: list[list] = [[], []]
        errors: list[str] = []

        def worker(i: int) -> None:
            try:
                start.wait(timeout=5)
                results[i] = list(fsm.on_observation_received("obs2"))
            except Exception as e:
                errors.append(f"Round {r}, thread {i}: {e}")

        t1 = threading.Thread(target=worker, args=(0,))
        t2 = threading.Thread(target=worker, args=(1,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert errors == [], f"Round {r}: unexpected thread errors: {errors}"

        # Verify: exactly one barrier release (only one thread returns
        # RETURN_OBS outcomes).
        winners = [i for i, outs in enumerate(results) if len(outs) > 0]
        assert len(winners) == 1, (
            f"Round {r}: expected exactly one release call, "
            f"got winners={winners}."
        )

        # Verify: the winner released both agents.
        released_ids = {
            o.agent_id
            for o in results[winners[0]]
            if o.type == FSMOutcomeType.RETURN_OBS
        }
        assert released_ids == {
            "A",
            "B",
        }, f"Round {r}: release must include both agents, got {released_ids}."

        assert (
            fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: A should be OBS_AVAILABLE after release."
        assert (
            fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: B should be OBS_AVAILABLE after release."


@pytest.mark.parametrize("lock_strategy", ["global", "per_agent"])
def test_sync_actions_concurrent_submit_then_apply_has_no_phantom_deny(
    make_agents_config: Callable[..., AgentsConfig],
    lock_strategy: LockStrategies,
) -> None:
    """Two threads submitting concurrently must not produce a phantom DENY.

    What we simulate:
    - Two agents call `on_action_received()` at the same time (sync-actions
    barrier case).
    - Both threads *first* ask the FSM what to do (collect outcomes),
      then *both* apply what the FSM told them (call `on_action_applied()`).

    Why this catches missing locks:
    - Without locking, it is possible that both threads observe the sync-
    actions barrier
      as satisfied and both return APPLY_ACTION for all agents.
    - If both then apply, the second apply of the same agent will hit DENY.
    """
    cfg = make_agents_config(
        sync_actions=True, sync_obs=False, obs_specs={"A": [], "B": []}
    )

    rounds = 200
    for r in range(rounds):
        fsm = FlowGamesFSM(cfg, lock_strategy=lock_strategy)

        # Amplify unlucky interleavings inside
        # on_action_received/on_action_applied.
        fsm._phase = YieldingDict(fsm._phase)
        fsm._pending_actions = YieldingDict(fsm._pending_actions)
        fsm._obs_ready_agents = YieldingDict(fsm._obs_ready_agents)

        # With empty obs_spec + async obs, agents start OBS_AVAILABLE: consume
        # once to reach COMPUTING_ACTION.
        assert (
            fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: A should start OBS_AVAILABLE."
        assert (
            fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: B should start OBS_AVAILABLE."

        out = fsm.on_obs_requested("A")
        assert (
            out.type == FSMOutcomeType.RETURN_OBS
        ), f"Round {r}: A should request initial obs."
        out = fsm.on_obs_consumed("A")
        assert (
            out.type == FSMOutcomeType.NO_OP
        ), f"Round {r}: A should consume initial obs."
        assert (
            fsm.phase_of_agent("A") == AgentPhase.COMPUTING_ACTION
        ), f"Round {r}: A should be COMPUTING_ACTION."

        out = fsm.on_obs_requested("B")
        assert (
            out.type == FSMOutcomeType.RETURN_OBS
        ), f"Round {r}: B should request initial obs."
        out = fsm.on_obs_consumed("B")
        assert (
            out.type == FSMOutcomeType.NO_OP
        ), f"Round {r}: B should consume initial obs."
        assert (
            fsm.phase_of_agent("B") == AgentPhase.COMPUTING_ACTION
        ), f"Round {r}: B should be COMPUTING_ACTION."

        start = threading.Barrier(2)
        after_decision = threading.Barrier(2)

        results: dict[str, list] = {"A": [], "B": []}
        errors: list[str] = []

        def worker(agent_id: str) -> None:
            try:
                start.wait(timeout=5)

                outs = fsm.on_action_received(agent_id)
                results[agent_id] = outs

                if any(o.type == FSMOutcomeType.DENY for o in outs):
                    deny = next(
                        o for o in outs if o.type == FSMOutcomeType.DENY
                    )
                    raise AssertionError(
                        f"Round {r}: {agent_id} got DENY "
                        f"from on_action_received(): {deny.reason}"
                    )

                # Critical: wait here so both threads decide before any thread
                # applies.
                after_decision.wait(timeout=5)

                for o in outs:
                    if o.type != FSMOutcomeType.APPLY_ACTION:
                        continue
                    assert (
                        o.agent_id is not None
                    ), f"Round {r}: APPLY_ACTION must include agent_id."
                    applied = fsm.on_action_applied(o.agent_id)
                    if applied.type == FSMOutcomeType.DENY:
                        raise AssertionError(
                            f"Round {r}: phantom DENY "
                            f"on_action_applied({o.agent_id}): "
                            f"{applied.reason}"
                        )

            except Exception as e:
                errors.append(str(e))

        t1 = threading.Thread(target=worker, args=("A",))
        t2 = threading.Thread(target=worker, args=("B",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert errors == [], f"Round {r}: errors:\n" + "\n".join(errors)

        assert (
            fsm.phase_of_agent("A") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: A should be OBS_AVAILABLE after apply."
        assert (
            fsm.phase_of_agent("B") == AgentPhase.OBS_AVAILABLE
        ), f"Round {r}: B should be OBS_AVAILABLE after apply."

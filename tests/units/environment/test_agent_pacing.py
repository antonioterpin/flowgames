"""Independent RPC pacing, cached observations, and per-topic ages."""

import threading
from typing import Any
from unittest.mock import Mock

import pytest

from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.pacing import IntervalGate
from flowgames.environment.state import FlowGamesEnvironmentState
from tests.support.null_logger import NullLogger


def _config(**kwargs: Any) -> AgentsConfig:
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=0,
        env_agent_server_name="test",
        agents={"A": AgentConfig(**kwargs)},
    )


def test_cached_observations_step_without_new_samples() -> None:
    """Cached mode bootstraps once, then delivers complete stale steps."""
    fsm = FlowGamesFSM(
        _config(
            obs_spec=[
                {"topic": "fast", "include_age": True},
                {"topic": "slow", "include_age": False},
            ],
            reward_spec=["reward"],
            async_obs=True,
            reuse_observations=True,
        )
    )
    fsm.on_observation_received("fast")
    assert not fsm.on_obs_requested("A").complete, "Wait for initial topics"
    fsm.on_observation_received("slow")
    assert not fsm.on_obs_requested("A").complete, "Wait for reward bootstrap"
    fsm.on_observation_received("reward")
    assert fsm.on_obs_requested("A").complete, "Initial package is complete"
    stale = fsm.on_obs_requested("A")
    assert stale.complete, "Cached samples must support another step"
    assert stale.fresh == (), "Reusing a value must not mark it fresh"
    fsm.reset()
    assert not fsm.on_obs_requested("A").complete, "Reset requires new data"


class _Clock:
    """Advance deterministic monotonic time whenever a condition waits."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 10.0
        self.waits: list[float] = []
        monkeypatch.setattr("time.perf_counter", lambda: self.now)

    def wait(self, timeout: float | None = None) -> None:
        assert timeout is not None, "Deterministic pacing waits need a deadline"
        self.waits.append(timeout)
        self.now += timeout


@pytest.mark.parametrize("interval", [0.0, 0.25])
def test_interval_gate_counts_computation_and_has_no_catchup(
    monkeypatch, interval: float
) -> None:
    """Only the remaining interval is waited; slow work creates no debt."""
    clock = _Clock(monkeypatch)
    condition = threading.Condition()
    monkeypatch.setattr(condition, "wait", clock.wait)
    gate = IntervalGate(interval, condition, lambda: False)
    assert gate.acquire(mark=True), "The first call is immediate"
    gate.release()
    clock.now += 0.1
    assert gate.acquire(mark=True), "A quick computation may need a wait"
    gate.release()
    assert clock.waits == (
        [pytest.approx(0.15)] if interval else []
    ), "Computation time must count toward the minimum interval"
    clock.now += 2
    assert gate.acquire(mark=True), "A slow computation has no extra wait"
    gate.release()
    assert gate.acquire(mark=True), "The next interval starts at actual service"
    gate.release()
    assert clock.waits == (
        [pytest.approx(0.15), 0.25] if interval else []
    ), "A stall must not accumulate catch-up credit"
    gate.reset()
    assert gate.acquire(mark=True), "A new episode starts without delay"
    gate.release()


def _environment(monkeypatch, *, config=None, **kwargs: Any) -> Any:
    """Exercise real RPC/FSM/state paths with fake transport and logging."""
    if config is None:
        config = _config(async_obs=True, async_actions=True, **kwargs)
    env = FlowGamesEnvironment.__new__(FlowGamesEnvironment)
    env.name = "paced-env"
    monkeypatch.setattr(
        "flowgames.environment.env.loggers",
        {env.name: Loggers(NullLogger(), NullLogger())},
    )
    env.agents_config = config
    env.state = FlowGamesEnvironmentState.initialize(config)
    env.state_lock = threading.Lock()
    env.fsm = FlowGamesFSM(config)
    env._rpc_calls_drained = threading.Condition()
    env._rpc_calls_active = 0
    env._closing = threading.Event()
    env._episode_transition = threading.Event()
    env._startup_transition = False
    env._done_flags_condition = threading.Condition()
    env._episode_ready_condition = threading.Condition()
    env._episode_done_seen_agents = set()
    env._shutdown_done_seen_agents = set()
    env._episode_ready_agents = set()
    env._action_batch_lock = threading.Lock()
    env._obs_gates = {
        agent: IntervalGate(
            cfg.min_obs_interval_s,
            env._rpc_calls_drained,
            env._rpc_pacing_cancelled,
        )
        for agent, cfg in config.agents.items()
    }
    env._action_gates = {
        agent: IntervalGate(
            cfg.min_action_interval_s,
            env._rpc_calls_drained,
            env._rpc_pacing_cancelled,
        )
        for agent, cfg in config.agents.items()
    }
    env._log = Mock()
    env.reward_fns = {"zero_reward": lambda _: 2.0}
    env.allowed_action_topics = {"motor"}
    env.publish = Mock()
    env.max_steps_per_episode = None
    return env


def test_rpc_intervals_are_independent_and_age_cached_data(monkeypatch) -> None:
    """Real RPC paths reuse data, count rewards, and pace actual actions."""
    clock = _Clock(monkeypatch)
    env = _environment(
        monkeypatch,
        obs_spec=[{"topic": "sensor", "include_age": True}],
        reuse_observations=True,
        min_obs_interval_s=0.2,
        min_action_interval_s=0.5,
    )
    monkeypatch.setattr(env._rpc_calls_drained, "wait", clock.wait)
    env.state = env.state.update_latest_measure("sensor", 3.0)
    env.fsm.on_observation_received("sensor")
    first = env.get_obs("A")
    assert first["observation"]["sensor_age_s"] == 0, "Fresh age starts at zero"
    action = {"agent_id": "A", "actions": {"motor": 1.0}}
    assert env.perform_action(action), "The first action applies immediately"
    clock.now += 0.1
    second = env.get_obs("A")
    assert clock.now == 10.2, "Only observation pacing should delay the poll"
    assert second["complete"], "Cached data must be a complete wrapper step"
    assert second["observation"]["sensor_age_s"] == pytest.approx(
        0.2
    ), "An unchanged sensor must report its actual age"
    assert second["obs_freshness"] == (
        ("sensor", "stale"),
    ), "Derived ages must not become bus-topic freshness entries"
    assert env.perform_action(
        action
    ), "The second action is accepted after waiting"
    assert (
        clock.now == 10.5
    ), "Action spacing must be independent of observation spacing"
    assert env.state.agents["A"].n_steps == 2, "Each applied action counts once"
    assert (
        env.state.agents["A"].cumulative_reward == 4
    ), "Each complete poll earns reward"
    assert env._rpc_calls_active == 0, "Finished RPCs must leave no drain debt"
    assert (
        env.state.measurement_times["motor"] == 10.5
    ), "Actions also have receipt times"


@pytest.mark.parametrize("operation", ["obs", "action"])
@pytest.mark.parametrize("closing", [False, True])
def test_lifecycle_interrupts_long_rpc_waits(
    monkeypatch, operation, closing
) -> None:
    """Lifecycle changes cancel waits and preserve done handshakes."""
    env = _environment(
        monkeypatch, min_obs_interval_s=3600, min_action_interval_s=3600
    )
    action = {"agent_id": "A", "actions": {"motor": 1.0}}
    call = (
        (lambda: env.get_obs("A"))
        if operation == "obs"
        else (lambda: env.perform_action(action))
    )
    call()
    waiting = threading.Event()
    original_wait = env._rpc_calls_drained.wait

    def wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(env._rpc_calls_drained, "wait", wait)
    results = []
    thread = threading.Thread(
        target=lambda: results.append(call()), daemon=True
    )
    thread.start()
    try:
        assert waiting.wait(1.0), "The second RPC must enter its interval wait"
        with env._rpc_calls_drained:
            (env._closing if closing else env._episode_transition).set()
            env._rpc_calls_drained.notify_all()
        thread.join(1.0)
        assert (
            not thread.is_alive()
        ), "Lifecycle must interrupt the long interval"
        if operation == "action":
            assert results == [False], "Cancelled actions must not dispatch"
            assert (
                env.publish.call_count == 1
            ), "Only the first action may publish"
        else:
            assert results[0][
                "run_done" if closing else "episode_done"
            ], "Interrupted observations must deliver the lifecycle flag"
            seen = (
                env._shutdown_done_seen_agents
                if closing
                else env._episode_done_seen_agents
            )
            assert (
                "A" in seen
            ), "Done delivery must satisfy the existing handshake"
        assert (
            env._rpc_calls_active == 0
        ), "Cancellation must drain RPC accounting"
    finally:
        with env._rpc_calls_drained:
            env._closing.set()
            env._rpc_calls_drained.notify_all()
        thread.join(1.0)


def test_sync_barrier_preserves_each_agents_action_interval(
    monkeypatch,
) -> None:
    """A barrier releases one batch only after each agent's pacing allows it."""
    clock = _Clock(monkeypatch)
    config = _config(async_obs=True, min_action_interval_s=0.5)
    config = config.update(
        agents={
            **config.agents,
            "B": AgentConfig(async_obs=True, min_action_interval_s=0.1),
        }
    )
    env = _environment(monkeypatch, config=config)
    monkeypatch.setattr(env._rpc_calls_drained, "wait", clock.wait)
    dispatched = []
    env.publish = lambda _topic, value: dispatched.append((value, clock.now))
    action_a = {"agent_id": "A", "actions": {"motor": 1.0}}
    action_b = {"agent_id": "B", "actions": {"motor": 2.0}}
    assert env.perform_action(action_a), "A is stored until B submits"
    assert not dispatched, "The action barrier must still hold"
    assert not env.perform_action(
        action_a
    ), "A pending action cannot be replaced"
    assert env.perform_action(action_b), "B releases the first batch"
    clock.now += 0.1
    assert env.perform_action(action_b), "B can submit its next action early"
    clock.now += 0.1
    assert env.perform_action(action_a), "A waits for its own minimum"
    assert dispatched == [
        (1.0, 10.0),
        (2.0, 10.0),
        (1.0, 10.5),
        (2.0, 10.5),
    ], "No action may violate its applied-action interval at barrier release"


def test_gate_serializes_calls_without_blocking_other_streams() -> None:
    """A queued same-stream call waits while independent streams can proceed."""
    condition = threading.Condition()
    gate = IntervalGate(0, condition, lambda: False)
    other = IntervalGate(0, condition, lambda: False)
    assert gate.acquire(), "The first call acquires its stream"
    started = threading.Event()
    acquired = threading.Event()

    def enter():
        started.set()
        if gate.acquire():
            acquired.set()
            gate.release()

    thread = threading.Thread(target=enter, daemon=True)
    thread.start()
    try:
        assert started.wait(1), "The queued caller must start"
        assert not acquired.is_set(), "A busy stream must serialize calls"
        assert other.acquire(), "Another stream must not be blocked"
        other.release()
    finally:
        gate.release()
        thread.join(1)
    assert acquired.is_set(), "Release must wake the queued call"


def test_filter_error_releases_rpc_gate(monkeypatch) -> None:
    """An exception must not leave an agent or lifecycle drain blocked."""

    def fail(_value):
        raise ValueError("filter failure")

    env = _environment(
        monkeypatch,
        obs_spec=[{"topic": "sensor", "include_age": False}],
        obs_filters={"sensor": fail},
    )
    env.state = env.state.update_latest_measure("sensor", 1.0)
    env.fsm.on_observation_received("sensor")
    with pytest.raises(ValueError, match="filter failure"):
        env.get_obs("A")
    assert env._rpc_calls_active == 0, "Exception paths must drain active RPCs"
    env.agents_config = env.agents_config.update(
        agents={"A": env.agents_config.agents["A"].update(obs_filters={})}
    )
    assert env.get_obs("A")["ready"], "The next call must not hang on the gate"


def test_partial_rpc_observations_include_ages_without_reward(
    monkeypatch,
) -> None:
    """Ages remain available during bootstrap before every topic arrives."""
    clock = _Clock(monkeypatch)
    env = _environment(
        monkeypatch,
        obs_spec=[
            {"topic": "fast", "include_age": True},
            {"topic": "slow", "include_age": True},
        ],
        reuse_observations=True,
    )
    env.state = env.state.update_latest_measure("fast", 7)
    env.fsm.on_observation_received("fast")
    first = env.get_obs("A")
    clock.now += 0.5
    second = env.get_obs("A")
    assert first["observation"] == {
        "fast": 7,
        "fast_age_s": 0,
    }, "Missing topics must have no fabricated age"
    assert (
        second["observation"]["fast_age_s"] == 0.5
    ), "Polling must not reset age"
    assert second["reward"] is None, "Partial polls must not compute reward"
    assert not second["complete"], "Bootstrap still requires the slow topic"


def test_episode_transition_wakes_and_drains_paced_rpc(monkeypatch) -> None:
    """The actual transition entry point must wake pacing condition waits."""
    env = _environment(monkeypatch, min_obs_interval_s=3600)
    env._last_on_topic_time_locks = {}
    env.gc_off_during_episodes = False
    env._log_process_memory = Mock()
    env.get_obs("A")
    waiting = threading.Event()
    original_wait = env._rpc_calls_drained.wait

    def wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(env._rpc_calls_drained, "wait", wait)
    feedbacks = []
    poll = threading.Thread(
        target=lambda: feedbacks.append(env.get_obs("A")), daemon=True
    )
    completed = threading.Event()

    def transition():
        env._prepare_episode_transition(wait_for_done_delivery=False)
        completed.set()

    reset = threading.Thread(target=transition, daemon=True)
    poll.start()
    try:
        assert waiting.wait(1), "The poll must enter its long interval wait"
        reset.start()
        assert completed.wait(
            1
        ), "Transition must wake and drain the paced poll"
        poll.join(1)
        assert feedbacks[0][
            "episode_done"
        ], "The poll must acknowledge episode end"
    finally:
        with env._rpc_calls_drained:
            env._closing.set()
            env._rpc_calls_drained.notify_all()
        poll.join(1)
        if reset.ident is not None:
            reset.join(1)


def test_previous_sync_dispatch_during_filtering_rechecks_interval(
    monkeypatch,
) -> None:
    """A concurrently released prior batch cannot bypass action spacing."""
    clock = _Clock(monkeypatch)
    config = _config(async_obs=True, min_action_interval_s=0.5)
    config = config.update(
        agents={
            **config.agents,
            "B": AgentConfig(async_obs=True),
        }
    )
    env = _environment(monkeypatch, config=config)
    monkeypatch.setattr(env._rpc_calls_drained, "wait", clock.wait)
    published = []
    env.publish = lambda _topic, value: published.append((value, clock.now))
    action_a = {"agent_id": "A", "actions": {"motor": 1.0}}
    action_b = {"agent_id": "B", "actions": {"motor": 2.0}}
    assert env.perform_action(
        action_a
    ), "A's first action must wait at the barrier"

    def release_previous_batch(value):
        assert env.perform_action(action_b), "B must apply the earlier batch"
        return value

    env.agents_config = config.update(
        agents={
            **config.agents,
            "A": config.agents["A"].update(
                action_filters={"motor": release_previous_batch}
            ),
        }
    )
    assert env.perform_action(action_a), "The next A submission must be paced"
    assert (
        clock.now == 10.5
    ), "A must count the dispatch that occurred during filtering"
    assert env.perform_action(action_b), "B must release the second batch"
    assert published == [
        (1.0, 10.0),
        (2.0, 10.0),
        (1.0, 10.5),
        (2.0, 10.5),
    ], "Both batches must honor A's actual dispatch interval"

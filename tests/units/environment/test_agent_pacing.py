"""Independent RPC pacing, cached observations, and per-topic ages."""

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from flowgames.environment.finite_state_machine.fsm import FlowGamesFSM
from flowgames.environment.finite_state_machine.types import FSMOutcomeType
from flowgames.environment.pacing import IntervalGate
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.environment.wrappers.gym_env import FlowGamesGymEnv
from flowgames.environment.wrappers.gymnasium_env import FlowGamesGymnasiumEnv
from tests.support.fake_portal import FakeFuture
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


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("lock_strategy", ["global", "per_agent"])
def test_pending_sync_action_preserves_observation_freshness(
    reuse: bool, lock_strategy: Any
) -> None:
    """Observation delivery waits through the barrier and actual dispatch."""
    config = _config(
        obs_spec=[{"topic": "sensor", "include_age": True}],
        async_obs=True,
        reuse_observations=reuse,
    )
    config = config.update(
        agents={"A": config.agents["A"], "B": config.agents["A"]}
    )
    fsm = FlowGamesFSM(config, lock_strategy=lock_strategy)
    fsm.on_observation_received("sensor")
    assert fsm.on_obs_requested("A").complete, "Bootstrap must remain available"
    fsm.on_action_received("A")
    fsm.on_observation_received("sensor")
    assert (
        fsm.on_obs_requested("A").type == FSMOutcomeType.DENY
    ), "A must wait for B's action"
    fsm.on_action_received("B")
    assert (
        fsm.on_obs_requested("A").type == FSMOutcomeType.DENY
    ), "Barrier release precedes dispatch"
    fsm.on_action_applied("A")
    observation = fsm.on_obs_requested("A")
    assert observation.complete, "Dispatch must release observation delivery"
    assert observation.fresh == (
        "sensor",
    ), "Blocked polls must preserve freshness"
    assert observation.obs_counts == (
        ("sensor", 2),
    ), "Count arrivals while waiting"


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
    env._t0_episode = None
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


@pytest.mark.parametrize(
    "wrapper_class", [FlowGamesGymEnv, FlowGamesGymnasiumEnv]
)
def test_cached_steps_follow_sync_dispatch_at_different_agent_speeds(
    monkeypatch: pytest.MonkeyPatch, wrapper_class: Any
) -> None:
    """A faster policy waits for its peer before returning a dispatched step."""
    config = _config(
        obs_spec=[{"topic": "sensor", "include_age": True}],
        async_obs=True,
        reuse_observations=True,
    )
    config = config.update(
        agents={"A": config.agents["A"], "B": config.agents["A"]}
    )
    env = _environment(monkeypatch, config=config)
    env.allowed_action_topics = {"A.motor", "B.motor"}
    env.state = env.state.update_latest_measure("sensor", 3.0)
    env.fsm.on_observation_received("sensor")
    waiting = {agent: threading.Event() for agent in config.agents}
    pending_feedback: dict[str, dict] = {}
    published: dict[str, list[float]] = {agent: [] for agent in config.agents}

    def publish(topic: str, value: np.ndarray) -> None:
        published[topic.split(".")[0]].append(float(value[0]))

    def get_obs(agent: str) -> FakeFuture:
        pending = env.state.agents[agent].pending_action is not None
        feedback = env.get_obs(agent)
        if pending:
            pending_feedback[agent] = feedback
            waiting[agent].set()
        return FakeFuture(feedback)

    env.publish = publish
    client = Mock(
        perform_action=lambda action: FakeFuture(env.perform_action(action)),
        get_obs=get_obs,
    )
    monkeypatch.setattr(
        "flowgames.environment.wrappers.base_wrapper.portal.Client",
        lambda *args, **kwargs: client,
    )
    wrappers = {
        agent: wrapper_class(
            agent_id=agent,
            rpc_host="localhost",
            rpc_port=1234,
            action_descriptions={
                f"{agent}.motor": {"type": "continuous", "size": 1}
            },
            obs_shapes={"sensor": (), "sensor_age_s": ()},
            obs_polling_freq=1000.0,
        )
        for agent in config.agents
    }
    for wrapper in wrappers.values():
        wrapper.reset()

    def step(agent: str, value: float, index: int) -> tuple:
        result = wrappers[agent].step(
            {f"{agent}.motor": np.array([value], dtype=np.float32)}
        )
        assert not result[2], "Each accepted action must produce a normal step"
        assert (
            len(published[agent]) == index + 1
        ), "Every successful step must correspond to one dispatch"
        assert published[agent][-1] == pytest.approx(
            value
        ), "The returned step must match its submitted command"
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            for index, fast in enumerate(("A", "A", "B")):
                slow = "B" if fast == "A" else "A"
                values = {"A": (index + 1) / 4, "B": -(index + 1) / 4}
                waiting[fast].clear()
                first = pool.submit(step, fast, values[fast], index)
                assert waiting[fast].wait(
                    2
                ), "The faster policy must reach observation polling"
                assert not pending_feedback[fast][
                    "ready"
                ], "Cached observations must wait for synchronous dispatch"
                assert (
                    not first.done()
                ), "A cached value cannot finish the pending step"
                assert not env.perform_action(
                    {
                        "agent_id": fast,
                        "actions": {
                            f"{fast}.motor": np.array([0.0], dtype=np.float32)
                        },
                    }
                ), "A duplicate submission must be rejected"
                second = pool.submit(step, slow, values[slow], index)
                for future in (first, second):
                    observation, reward, *_ = future.result(timeout=2)
                    assert (
                        observation["sensor"] == 3.0
                    ), "Reuse the bootstrapped sensor value"
                    assert reward == 2.0, "Accepted steps receive a reward"
        finally:
            with env._rpc_calls_drained:
                env._closing.set()
                env._rpc_calls_drained.notify_all()

    for agent in config.agents:
        assert (
            env.state.agents[agent].n_steps == 3
        ), "Count each dispatched action once"
        assert (
            env.state.agents[agent].cumulative_reward == 8.0
        ), "Only reset and the three completed steps receive rewards"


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


def test_empty_observations_count_complete_deliveries_and_reset(
    monkeypatch,
) -> None:
    """Sensor-free policy inputs still have an episode-local delivery count."""
    env = _environment(monkeypatch, obs_spec=[], reward_spec=["force"])
    assert not env.get_obs("A")["complete"], "Wait for reward measurements"
    assert (
        env.state.agents["A"].n_observations == 0
    ), "Partial polls are not deliveries"
    for count in (1, 2):
        env.state = env.state.update_latest_measure("force", 4.0)
        env.fsm.on_observation_received("force")
        feedback = env.get_obs("A")
        assert feedback[
            "complete"
        ], "Deliver rewards without sensor observations"
        assert (
            feedback["observation"] == {}
        ), "Retain the empty policy input set"
        assert (
            env.state.agents["A"].n_observations == count
        ), "Count complete polls independently of actions"
    env._reset_and_log_agents()
    assert (
        env.state.agents["A"].n_observations == 0
    ), "A new episode restarts delivery history"

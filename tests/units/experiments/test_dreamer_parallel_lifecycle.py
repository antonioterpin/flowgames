"""Regression tests for finite FlowGames shutdown in parallel Dreamer runs."""

from __future__ import annotations

import functools
import multiprocessing
import threading
import time
import types
from pathlib import Path
from typing import Any

import elements
import jax
import numpy as np
import portal
import pytest

# Importing the launcher installs the vendored Dreamer/Embodied roots on
# sys.path, matching the production entry point.
# isort: off
from experiments.drag_control.common.agents.dreamer.dreamerv3 import (  # noqa: F401
    main as _main,
)
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
import embodied  # type: ignore
from embodied.jax.agent import Agent as JaxAgent  # type: ignore

# isort: on


class _FiniteEnv:
    """Finite environment that rejects the reset following its final episode."""

    def __init__(self, events: Any, failure: type[Exception] | None = None):
        """Initialize a finite environment test double.

        Args:
            events: Cross-process lifecycle event recorder.
            failure: Optional exception raised at finite-run exhaustion.

        Returns:
            None.
        """
        self.events = events
        self.failure = failure
        self.resets = 0
        self.steps = 0
        self.obs_space = {
            "obs": elements.Space(np.float32),
            "reward": elements.Space(np.float32),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
        }
        self.act_space = {
            "action": elements.Space(np.float32, (1,), -1, 1),
            "reset": elements.Space(bool),
        }

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        """Emit one short episode, then raise the configured reset exception.

        Args:
            action: Dreamer action containing the synthetic reset flag.

        Returns:
            The next synthetic environment observation.
        """
        if action["reset"]:
            self.resets += 1
            self.events.append(f"reset:{self.resets}")
            if self.resets == 2:
                raise (self.failure or FlowGamesRunDoneError)("run complete")
            return self._obs(first=True)
        self.steps += 1
        self.events.append(f"step:{self.steps}")
        return self._obs(last=True)

    def _obs(self, first: bool = False, last: bool = False) -> dict[str, Any]:
        """Build a scalar observation with explicit episode boundary flags.

        Args:
            first: Whether the observation starts an episode.
            last: Whether the observation terminates an episode.

        Returns:
            A Dreamer-compatible observation dictionary.
        """
        return {
            "obs": np.float32(self.steps),
            "reward": np.float32(1),
            "is_first": first,
            "is_last": last,
            "is_terminal": last,
        }

    def close(self) -> None:
        """Record environment closure.

        Args:
            None.

        Returns:
            None.
        """
        self.events.append("env_closed")


class _Agent:
    """Small agent recording policy, training, and checkpoint activity."""

    def __init__(self, events: Any):
        """Initialize the agent with a shared event recorder.

        Args:
            events: Cross-process lifecycle event recorder.

        Returns:
            None.
        """
        self.events = events

    def init_policy(self, batch: int) -> dict[str, np.ndarray]:
        """Create initial policy state.

        Args:
            batch: Number of policy states to initialize.

        Returns:
            Zero-valued policy state for the batch.
        """
        return {"state": np.zeros((batch, 1), np.float32)}

    def policy(self, carry: Any, obs: dict[str, Any]) -> tuple[Any, Any, Any]:
        """Return a zero action and record policy execution.

        Args:
            carry: Current policy state.
            obs: Batched environment observation.

        Returns:
            Updated carry, action dictionary, and empty outputs.
        """
        self.events.append("policy")
        batch = obs["reward"].shape[0]
        return carry, {"action": np.zeros((batch, 1), np.float32)}, {}

    def init_train(self, batch: int) -> None:
        """Create the stateless training carry.

        Args:
            batch: Training batch size.

        Returns:
            None.
        """
        return None

    def init_report(self, batch: int) -> None:
        """Create the stateless reporting carry.

        Args:
            batch: Reporting batch size.

        Returns:
            None.
        """
        return None

    def stream(self, stream: Any) -> Any:
        """Return the supplied stream without transformation.

        Args:
            stream: Replay stream supplied by the runner.

        Returns:
            The original stream.
        """
        return stream

    def train(self, carry: Any, batch: Any) -> tuple[Any, Any, Any]:
        """Record one learner update.

        Args:
            carry: Current training state.
            batch: Replay batch supplied to the learner.

        Returns:
            Unchanged carry, empty outputs, and empty metrics.
        """
        self.events.append("train")
        return carry, {}, {}

    def report(self, carry: Any, batch: Any) -> tuple[Any, Any]:
        """Produce an empty learner report.

        Args:
            carry: Current reporting state.
            batch: Replay batch supplied for reporting.

        Returns:
            Unchanged carry and empty metrics.
        """
        return carry, {}

    def save(self) -> dict[str, Any]:
        """Record checkpoint serialization.

        Args:
            None.

        Returns:
            Minimal serializable agent state.
        """
        self.events.append("checkpoint")
        return {"value": np.asarray(1)}

    def load(self, data: dict[str, Any]) -> None:
        """Accept restored agent state.

        Args:
            data: Agent state loaded by the checkpoint helper.

        Returns:
            None.
        """
        return None


class _Replay:
    """In-memory replay double that records terminal insertion ordering."""

    length = 1

    def __init__(self, events: Any):
        """Initialize empty replay storage.

        Args:
            events: Cross-process lifecycle event recorder.

        Returns:
            None.
        """
        self.events = events
        self.items: list[dict[str, Any]] = []

    def add(self, item: dict[str, Any], envid: int) -> None:
        """Store a transition and record whether it is terminal.

        Args:
            item: Transition to insert.
            envid: Source environment identifier.

        Returns:
            None.
        """
        self.items.append(item)
        self.events.append(f"replay:{bool(item['is_last'])}")

    def update(self, data: Any) -> None:
        """Accept a replay-priority update.

        Args:
            data: Update payload supplied by the learner.

        Returns:
            None.
        """
        return None

    def stats(self) -> dict[str, Any]:
        """Return empty replay statistics.

        Args:
            None.

        Returns:
            An empty statistics dictionary.
        """
        return {}

    def save(self) -> dict[str, Any]:
        """Serialize the number of stored replay items.

        Args:
            None.

        Returns:
            Minimal replay checkpoint state.
        """
        return {"items": len(self.items)}

    def load(self, data: dict[str, Any]) -> None:
        """Accept restored replay state.

        Args:
            data: Replay state loaded by the checkpoint helper.

        Returns:
            None.
        """
        return None


class _Logger:
    """Logger double recording submission, flush, and close ordering."""

    def __init__(self, events: Any):
        """Initialize the logger with a shared event recorder.

        Args:
            events: Cross-process lifecycle event recorder.

        Returns:
            None.
        """
        self.events = events
        self.step = elements.Counter()

    def add(self, metrics: Any, prefix: str | None = None) -> None:
        """Record a metric or transition submission.

        Args:
            metrics: Metrics submitted by a runner worker.
            prefix: Optional metric namespace prefix.

        Returns:
            None.
        """
        self.events.append("logger_submission")

    def write(self) -> None:
        """Record an output flush.

        Args:
            None.

        Returns:
            None.
        """
        self.events.append("logger_write")

    def close(self) -> None:
        """Record logger closure.

        Args:
            None.

        Returns:
            None.
        """
        self.events.append("logger_closed")


def _make_agent(events: Any) -> _Agent:
    """Create the agent double in a Portal worker.

    Args:
        events: Cross-process lifecycle event recorder.

    Returns:
        A minimal agent test double.
    """
    return _Agent(events)


def _make_replay(events: Any) -> _Replay:
    """Create replay storage sharing the cross-process event recorder.

    Args:
        events: Cross-process lifecycle event recorder.

    Returns:
        Empty replay storage.
    """
    return _Replay(events)


def _make_env(
    events: Any, failure: type[Exception] | None, envid: int
) -> _FiniteEnv:
    """Create a finite environment for the requested Portal worker.

    Args:
        events: Cross-process sequence used to assert lifecycle ordering.
        failure: Optional exception raised instead of normal run completion.
        envid: Environment identifier required by the production factory API.

    Returns:
        A finite environment test double.
    """
    return _FiniteEnv(events, failure)


def _make_stream(replay: _Replay, source: str):
    """Yield the latest replay item in the batched learner representation.

    Args:
        replay: Replay storage to sample.
        source: Named Dreamer sample stream.

    Returns:
        An iterator yielding batched replay items.
    """
    while True:
        while not replay.items:
            time.sleep(0.001)
        yield {
            key: np.asarray([[value]])
            for key, value in replay.items[-1].items()
        }


def _make_logger(events: Any) -> _Logger:
    """Create the logger double in its Portal worker.

    Args:
        events: Cross-process lifecycle event recorder.

    Returns:
        A logger test double.
    """
    return _Logger(events)


def _args(tmp_path: Path) -> elements.Config:
    """Build the smallest complete parallel-run configuration for tests.

    Args:
        tmp_path: Temporary directory used for real checkpoint persistence.

    Returns:
        Configuration for one actor, environment, replay, and logger.
    """
    return elements.Config(
        actor_batch=1,
        envs=1,
        eval_envs=0,
        actor_addr="localhost:{auto}",
        replay_addr="localhost:{auto}",
        logger_addr="localhost:{auto}",
        agent_process=True,
        remote_envs=False,
        remote_replay=False,
        actor_threads=1,
        log_every=0,
        report_every=0,
        save_every=0,
        usage={
            "psutil": False,
            "nvsmi": False,
            "gputil": False,
            "malloc": False,
            "gc": False,
        },
        batch_size=1,
        batch_length=1,
        train_ratio=1,
        from_checkpoint="",
        from_checkpoint_regex=".*",
        logdir=str(tmp_path),
        consec_report=1,
        report_batches=1,
        episode_timeout=10,
    )


def _actor_test_client(*args: Any, **kwargs: Any) -> types.SimpleNamespace:
    """Create a no-op Portal client for actor startup tests.

    Args:
        *args: Positional client constructor arguments.
        **kwargs: Keyword client constructor arguments.

    Returns:
        A client double supporting actor shutdown and statistics.
    """
    return types.SimpleNamespace(close=lambda: None, stats=lambda: {})


def _run_actor_startup(
    monkeypatch: pytest.MonkeyPatch,
    *,
    warmup_error: Exception | None = None,
    event_log: list[str] | None = None,
) -> list[str]:
    """Run actor startup against doubles and return lifecycle events.

    Args:
        monkeypatch: Fixture used to replace Portal networking.
        warmup_error: Optional failure raised by the policy warmup hook.
        event_log: Optional list populated before a startup failure propagates.

    Returns:
        Ordered actor startup events.
    """
    events = event_log if event_log is not None else []

    class Agent:
        """Actor agent double with an optional failing warmup hook."""

        def init_policy(self, batch_size: int) -> dict[str, np.ndarray]:
            """Create the initial actor carry.

            Args:
                batch_size: Number of actor states to create.

            Returns:
                Batched zero-valued carry.
            """
            events.append("init_policy")
            return {"state": np.zeros((batch_size, 1), np.float32)}

        def precompile_policy(self, batch_size: int) -> None:
            """Record policy warmup or raise the configured failure.

            Args:
                batch_size: Actor batch size passed by the runner.

            Returns:
                None.
            """
            events.append(f"warmup:{batch_size}")
            if warmup_error is not None:
                raise warmup_error
            events.append("warmup_complete")

    barrier_waits = 0

    def wait_for_checkpoint_and_warmup() -> None:
        """Record both actor/learner startup rendezvous in order."""
        nonlocal barrier_waits
        barrier_waits += 1
        event = (
            "checkpoint_restored" if barrier_waits == 1 else "learner_continues"
        )
        events.append(event)

    def abort_startup() -> None:
        """Record cancellation of the learner's warmup rendezvous."""
        events.append("barrier_aborted")

    def make_server(*args: Any, **kwargs: Any) -> types.SimpleNamespace:
        """Create an actor server double while recording its lifecycle.

        Args:
            *args: Positional server constructor arguments.
            **kwargs: Keyword server constructor arguments.

        Returns:
            A server double supporting the actor lifecycle.
        """
        events.append("server_construct")
        return types.SimpleNamespace(
            bind=lambda *args, **kwargs: None,
            start=lambda **kwargs: events.append("server_start"),
            close=lambda: None,
            stats=lambda: {},
        )

    monkeypatch.setattr(
        embodied.run.parallel.portal, "Client", _actor_test_client
    )
    monkeypatch.setattr(
        embodied.run.parallel.portal, "BatchServer", make_server
    )
    requested = threading.Event()
    requested.set()
    embodied.run.parallel.parallel_actor(
        Agent(),
        types.SimpleNamespace(
            wait=wait_for_checkpoint_and_warmup,
            abort=abort_startup,
        ),
        types.SimpleNamespace(
            actor_batch=3,
            log_every=0,
            actor_threads=1,
            logger_addr="logger",
            replay_addr="replay",
            actor_addr="actor",
        ),
        lifecycle={
            "requested": requested,
            "actor_flushed": threading.Event(),
        },
    )
    return events


def test_actor_warms_policy_after_restore_before_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm the actor batch after restore and before exposing its server.

    Args:
        monkeypatch: Fixture used to replace Portal networking.

    Returns:
        None.
    """
    events = _run_actor_startup(monkeypatch)

    assert events == [
        "init_policy",
        "checkpoint_restored",
        "warmup:3",
        "warmup_complete",
        "learner_continues",
        "server_construct",
        "server_start",
    ], f"Unexpected actor readiness ordering: {events}"


def test_actor_does_not_start_server_when_warmup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the actor endpoint unavailable when policy warmup fails.

    Args:
        monkeypatch: Fixture used to replace Portal networking.

    Returns:
        None.
    """
    events: list[str] = []
    with pytest.raises(RuntimeError, match="warmup failed"):
        _run_actor_startup(
            monkeypatch,
            warmup_error=RuntimeError("warmup failed"),
            event_log=events,
        )
    assert (
        "server_construct" not in events
    ), f"Actor server was constructed after a failed warmup: {events}"
    assert (
        "server_start" not in events
    ), f"Actor server was started after a failed warmup: {events}"
    assert (
        "barrier_aborted" in events
    ), f"Failed warmup did not release the learner rendezvous: {events}"


def test_learner_cannot_continue_while_policy_warmup_is_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hold learner startup and actor serving behind policy warmup.

    Args:
        monkeypatch: Fixture used to replace Portal networking.

    Returns:
        None.
    """
    events: list[str] = []
    warmup_started = threading.Event()
    finish_warmup = threading.Event()
    requested = threading.Event()
    requested.set()
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    class Agent:
        """Agent double whose policy warmup remains blocked on demand."""

        def init_policy(self, batch_size: int) -> dict[str, np.ndarray]:
            """Create the actor's initial carry.

            Args:
                batch_size: Number of actor states to initialize.

            Returns:
                Batched zero-valued carry.
            """
            return {"state": np.zeros((batch_size, 1), np.float32)}

        def precompile_policy(self, batch_size: int) -> None:
            """Block policy warmup until the test explicitly releases it.

            Args:
                batch_size: Actor batch size supplied by the runner.

            Returns:
                None.
            """
            events.append(f"warmup_begin:{batch_size}")
            warmup_started.set()
            assert finish_warmup.wait(1.0), "Test did not release policy warmup"
            events.append("warmup_end")

    def make_server(*args: Any, **kwargs: Any) -> types.SimpleNamespace:
        """Create a server double and record when it becomes available.

        Args:
            *args: Positional server constructor arguments.
            **kwargs: Keyword server constructor arguments.

        Returns:
            A no-op actor server.
        """
        events.append("server_construct")
        return types.SimpleNamespace(
            bind=lambda *args, **kwargs: None,
            start=lambda **kwargs: events.append("server_start"),
            close=lambda: None,
            stats=lambda: {},
        )

    def run_actor() -> None:
        """Run the production actor startup path and capture failures."""
        try:
            embodied.run.parallel.parallel_actor(
                Agent(),
                barrier,
                types.SimpleNamespace(
                    actor_batch=2,
                    log_every=0,
                    actor_threads=1,
                    logger_addr="logger",
                    replay_addr="replay",
                    actor_addr="actor",
                ),
                lifecycle={
                    "requested": requested,
                    "actor_flushed": threading.Event(),
                },
            )
        except BaseException as error:
            errors.append(error)

    def run_learner_startup() -> None:
        """Model checkpoint restore and the learner's two rendezvous."""
        events.append("checkpoint_restored")
        barrier.wait()
        barrier.wait()
        events.append("learner_continues")

    monkeypatch.setattr(
        embodied.run.parallel.portal, "Client", _actor_test_client
    )
    monkeypatch.setattr(
        embodied.run.parallel.portal, "BatchServer", make_server
    )
    actor_thread = threading.Thread(target=run_actor)
    learner_thread = threading.Thread(target=run_learner_startup)
    actor_thread.start()
    learner_thread.start()

    assert warmup_started.wait(1.0), "Actor never entered policy warmup"
    assert (
        "learner_continues" not in events
    ), f"Learner passed the second barrier during warmup: {events}"
    assert (
        "server_start" not in events
    ), f"Actor server started before warmup completed: {events}"
    finish_warmup.set()
    actor_thread.join(1.0)
    learner_thread.join(1.0)

    assert not actor_thread.is_alive(), "Actor startup thread did not exit"
    assert not learner_thread.is_alive(), "Learner startup thread did not exit"
    assert not errors, f"Actor startup failed: {errors}"
    assert events.index("warmup_end") < events.index(
        "learner_continues"
    ), f"Learner continued before warmup completed: {events}"
    assert events.index("warmup_end") < events.index(
        "server_start"
    ), f"Actor server started before warmup completed: {events}"


def test_jax_policy_warmup_uses_real_shape_without_state_leaks() -> None:
    """Compile the full dummy policy path without changing actor state."""
    agent = object.__new__(JaxAgent)
    agent.obs_space = {
        "sensor": elements.Space(np.float32, (2,)),
        "index": elements.Space(np.int32, (1,)),
        "reward": elements.Space(np.float32),
        "is_first": elements.Space(bool),
        "is_last": elements.Space(bool),
        "is_terminal": elements.Space(bool),
    }
    agent.policy_lock = threading.Lock()
    agent.n_actions = elements.Counter(17)
    agent.pending_sync = None
    traces: list[str] = []
    observations: list[dict[str, np.ndarray]] = []
    modes: list[str] = []

    def compiled_policy(
        state: jax.Array, sensor: jax.Array, *, mode: str
    ) -> tuple[jax.Array, jax.Array]:
        """Represent the compiled core policy used by the test double.

        Args:
            state: Dummy recurrent state.
            sensor: Dummy batched sensor observation.
            mode: Static policy execution mode.

        Returns:
            Updated recurrent state and action.
        """
        traces.append(mode)
        return state + 1, sensor[:, :1]

    compiled = jax.jit(compiled_policy, static_argnames=("mode",))

    def init_policy(batch_size: int) -> dict[str, np.ndarray]:
        """Create an isolated dummy recurrent state.

        Args:
            batch_size: Number of recurrent states to create.

        Returns:
            Batched dummy carry.
        """
        return {"state": np.zeros((batch_size, 1), np.float32)}

    def policy(
        carry: dict[str, Any], obs: dict[str, np.ndarray], mode: str = "train"
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Exercise stack, compiled policy, split, and output handling.

        Args:
            carry: Dummy recurrent policy state.
            obs: Batched dummy observation tree.
            mode: Static policy execution mode.

        Returns:
            Updated carry, action, and output dictionaries.
        """
        with agent.n_actions.lock:
            agent.n_actions.value += 1
        observations.append({key: value.copy() for key, value in obs.items()})
        modes.append(mode)
        traces.append("stack")
        state, action = compiled(carry["state"], obs["sensor"], mode=mode)
        traces.append("split")
        output = {"handled": action + 1}
        traces.append("output")
        return {"state": state}, {"action": action}, output

    agent.init_policy = init_policy
    agent.policy = policy

    agent.precompile_policy(4)
    real_carry = agent.init_policy(4)
    real_obs = agent._zeros(agent.obs_space, (4,))
    agent.policy(real_carry, real_obs, mode="train")

    dummy = observations[0]
    assert set(dummy) == set(agent.obs_space), "Warmup changed observation keys"
    for key, space in agent.obs_space.items():
        assert dummy[key].shape == (
            4,
            *space.shape,
        ), f"Warmup shape for {key!r} does not match the actor batch and space"
        assert (
            dummy[key].dtype == space.dtype
        ), f"Warmup dtype for {key!r} does not match its declared space"
    assert np.all(dummy["reward"] == 0), "Warmup reward must be zero"
    assert np.all(dummy["is_first"]), "Warmup must represent an initial obs"
    assert not np.any(dummy["is_last"]), "Warmup must not terminate an episode"
    assert not np.any(
        dummy["is_terminal"]
    ), "Warmup must not represent a terminal observation"
    assert modes == ["train", "train"], "Warmup must compile actor train mode"
    assert (
        traces.count("train") == 1
    ), "The first real-shaped policy call must reuse the warmup compilation"
    assert traces[:4] == [
        "stack",
        "train",
        "split",
        "output",
    ], f"Warmup did not exercise the complete public policy path: {traces}"
    assert (
        int(agent.n_actions) == 18
    ), "Warmup must preserve action index 17; only the real call may consume 18"
    assert np.all(
        real_carry["state"] == 0
    ), "The discarded dummy carry must not leak into the actor carry"
    assert (
        agent.pending_sync is None
    ), "Warmup must not change pending sync state"


def test_finite_parallel_run_flushes_and_exits_cleanly(tmp_path: Path) -> None:
    """Drain the final transition and checkpoint without a synthetic episode.

    Args:
        tmp_path: Temporary directory for real checkpoint files.

    Returns:
        None.
    """
    with multiprocessing.Manager() as manager:
        events = manager.list()
        portal.reset()
        portal.setup(ipv6=False)
        embodied.run.parallel.combined(
            functools.partial(_make_agent, events),
            functools.partial(_make_replay, events),
            functools.partial(_make_replay, events),
            functools.partial(_make_env, events, None),
            functools.partial(_make_env, events, None),
            _make_stream,
            functools.partial(_make_logger, events),
            _args(tmp_path),
            run_done_error=FlowGamesRunDoneError,
        )
        recorded = list(events)

    assert (
        recorded.count("policy") == 2
    ), "The actor must process exactly the initial and terminal observations"
    assert (
        "reset:2" in recorded
    ), "The environment must attempt the reset that signals run exhaustion"
    assert (
        "reset:3" not in recorded
    ), "Graceful shutdown must not fabricate an additional episode reset"
    assert (
        "replay:True" in recorded
    ), "The final terminal transition must reach replay before shutdown"
    assert (
        "logger_submission" in recorded
    ), "The final transition must reach the logger before shutdown"
    final_checkpoint = len(recorded) - 1 - recorded[::-1].index("checkpoint")
    assert final_checkpoint < recorded.index(
        "logger_closed"
    ), "Final checkpoint persistence must finish before logger shutdown"


def test_unrelated_environment_error_is_not_graceful(tmp_path: Path) -> None:
    """Preserve Portal worker failure semantics for unrelated exceptions.

    Args:
        tmp_path: Temporary directory for checkpoint files.

    Returns:
        None.
    """
    with multiprocessing.Manager() as manager:
        events = manager.list()
        portal.reset()
        portal.setup(ipv6=False)
        with pytest.raises(RuntimeError, match=r"parallel_env.*crashed"):
            embodied.run.parallel.combined(
                functools.partial(_make_agent, events),
                functools.partial(_make_replay, events),
                functools.partial(_make_replay, events),
                functools.partial(_make_env, events, ValueError),
                functools.partial(_make_env, events, ValueError),
                _make_stream,
                functools.partial(_make_logger, events),
                _args(tmp_path),
                run_done_error=FlowGamesRunDoneError,
            )


def test_prefetch_treats_source_exhaustion_as_normal_completion() -> None:
    """Propagate finite stream exhaustion without crashing the worker thread.

    Args:
        None.

    Returns:
        None.
    """
    stream = embodied.streams.Prefetch(iter(()))
    iterator = iter(stream)
    with pytest.raises(StopIteration):
        next(iterator)
    stream.worker.join()
    assert (
        stream.worker.exitcode == 0
    ), "Normal source exhaustion must let the Prefetch worker exit successfully"

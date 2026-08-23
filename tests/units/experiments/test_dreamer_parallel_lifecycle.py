"""Regression tests for finite FlowGames shutdown in parallel Dreamer runs."""

from __future__ import annotations

import functools
import multiprocessing
import time
from pathlib import Path
from typing import Any

import elements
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

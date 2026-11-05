"""Collect a topic for a fixed duration and aggregate its samples once."""

import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.environment import env as env_module
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.environment.types import FlowGamesCmd


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Drive topic arrivals and elapsed time without starting devices."""
    env = object.__new__(FlowGamesEnvironment)
    env.name = "env"
    env.state = FlowGamesEnvironmentState(agents={}, extra={"kept": 7})
    env.state_lock = threading.Lock()
    env._shutdown_requested = threading.Event()
    env._closing = threading.Event()
    env._log = MagicMock()
    clock = SimpleNamespace(now=0.0, deliver=lambda: None)

    def sleep(duration: float) -> None:
        clock.deliver()
        clock.now += duration

    monkeypatch.setattr(
        env_module,
        "time",
        SimpleNamespace(
            perf_counter=lambda: clock.now,
            sleep=sleep,
            monotonic=env_module.time.monotonic,
        ),
    )
    monkeypatch.setitem(
        env_module.loggers, "env", SimpleNamespace(summary=MagicMock())
    )
    return env, clock


def test_collection_clock_does_not_drive_unrelated_threads(
    collector: Any,
) -> None:
    """Transport threads retain their normal clock during collection tests."""
    _, clock = collector
    worker = threading.Thread(target=lambda: time.sleep(0.01))
    worker.start()
    worker.join(2)
    assert not worker.is_alive(), "The unrelated sleep must finish"
    assert clock.now == 0.0, "Other threads cannot advance collection time"


def test_duration_starts_at_registration_and_does_not_need_a_final_sample(
    collector: Any,
) -> None:
    """Stop on time even when the sensor goes silent after its first sample."""
    env, clock = collector
    payload = np.array([1.0, 3.0])
    callbacks = []

    def deliver() -> None:
        if not callbacks:
            callback = env._data_collection_callbacks["forces"]
            callbacks.append(callback)
            callback(payload)
            payload[:] = 99

    clock.deliver = deliver
    aggregate = MagicMock(side_effect=lambda samples: np.mean(samples, axis=0))
    result = env.collect_data("forces", 0.2, aggregate)
    np.testing.assert_array_equal(result, [1.0, 3.0])
    assert clock.now == pytest.approx(0.2), "Collect for the requested duration"
    aggregate.assert_called_once()
    callbacks[0]([100.0, 100.0])
    assert (
        len(aggregate.call_args.args[0]) == 1
    ), "Late callbacks cannot extend the finished batch"
    assert (
        not env._data_collection_callbacks
    ), "Remove the temporary subscription"


def test_empty_input_is_passed_to_the_aggregation(collector: Any) -> None:
    """The aggregation decides what an empty measurement means."""
    env, clock = collector
    assert (
        env.collect_data("silent", 0.1, len) == 0
    ), "Do not fabricate a sample"
    assert clock.now == pytest.approx(0.1), "Silence cannot extend the duration"


def test_arrivals_after_the_deadline_are_excluded(collector: Any) -> None:
    """A late wakeup cannot extend the sample window."""
    env, clock = collector

    def deliver_late() -> None:
        clock.now = 0.2
        env._data_collection_callbacks["sensor"](5.0)

    clock.deliver = deliver_late
    assert (
        env.collect_data("sensor", 0.1, len) == 0
    ), "Discard messages outside the interval"


def test_an_active_collection_cannot_be_overwritten(collector: Any) -> None:
    """Overlapping requests for one topic preserve its existing callback."""
    env, _ = collector
    callback = MagicMock()
    env._data_collection_callbacks = {"sensor": callback}
    with pytest.raises(RuntimeError, match="Collection already active"):
        env.collect_data("sensor", 0.1, len)
    assert (
        env._data_collection_callbacks["sensor"] is callback
    ), "Do not replace an active collection"


def test_copy_failure_reaches_the_waiting_collector(collector: Any) -> None:
    """An unreadable payload cannot silently disappear from the measurement."""
    env, clock = collector

    class BadSample:
        def __deepcopy__(self, memo: dict) -> Any:
            raise ValueError("unreadable payload")

    clock.deliver = lambda: env._data_collection_callbacks["sensor"](
        BadSample()
    )
    with pytest.raises(
        RuntimeError, match=r"Could not collect sample.*unreadable payload"
    ):
        env.collect_data("sensor", 0.1, len)
    assert (
        not env._data_collection_callbacks
    ), "Unregister after a callback failure"


def test_each_collection_aggregates_only_its_own_messages(
    collector: Any,
) -> None:
    """Repeated resets use fresh batches and leave other topics alone."""
    env, clock = collector
    env._data_collection_callbacks = {"other": lambda _: None}
    batches = []
    for reading in (2.0, 8.0):
        sent = []

        def deliver() -> None:
            if not sent:
                env._data_collection_callbacks["sensor"]({"value": reading})
                sent.append(reading)

        clock.deliver = deliver
        batches.append(
            env.collect_data("sensor", 0.1, lambda samples: samples[0]["value"])
        )
    assert batches == [2.0, 8.0], "Do not carry readings between reset stages"
    assert set(env._data_collection_callbacks) == {
        "other"
    }, "Retain unrelated callbacks"


def test_copy_failure_at_the_deadline_cannot_produce_a_partial_result(
    collector: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A callback finishing at the deadline must still report its failure."""
    env, clock = collector
    copying = threading.Event()
    deadline = threading.Event()

    class BadSample:
        def __deepcopy__(self, memo: dict) -> Any:
            copying.set()
            assert deadline.wait(2), "The collector must reach its deadline"
            raise ValueError("unfinished sample")

    def now() -> float:
        if clock.now >= 0.1:
            deadline.set()
        return clock.now

    worker = threading.Thread(
        target=lambda: env._data_collection_callbacks["sensor"](BadSample())
    )

    def deliver() -> None:
        worker.start()
        assert copying.wait(2), "The callback must start copying the sample"
        clock.deliver = lambda: None

    monkeypatch.setattr(env_module.time, "perf_counter", now)
    clock.deliver = deliver
    aggregate = MagicMock()
    try:
        with pytest.raises(RuntimeError, match="unfinished sample"):
            env.collect_data("sensor", 0.1, aggregate)
    finally:
        deadline.set()
        worker.join(2)
    assert not worker.is_alive(), "The callback must finish during cleanup"
    aggregate.assert_not_called()


def test_reset_collection_keeps_and_logs_the_aggregate(collector: Any) -> None:
    """Timed resets store and log the aggregation as named metrics."""
    env, clock = collector
    clock.deliver = lambda: env._data_collection_callbacks["forces"](4.0)
    command = FlowGamesCmd(
        "data_collection",
        {
            "topic": "forces",
            "duration": 0.1,
            "fn": lambda samples: {"mean": float(np.mean(samples))},
        },
    )
    env._execute_local_command(command, step_idx=1)
    assert env.state.extra == {
        "kept": 7,
        "mean": 4.0,
    }, "Preserve state and save the aggregation without a ready flag"
    env._log.assert_any_call(
        logger_id="env",
        level="summary",
        prefix="data_collection",
        values={"mean": 4.0},
    )


def test_shutdown_cancels_collection_without_aggregating(
    collector: Any,
) -> None:
    """Cancellation removes the callback and cannot publish a partial result."""
    env, clock = collector
    clock.deliver = env._shutdown_requested.set
    aggregate = MagicMock()
    with pytest.raises(env_module._ResetCancelledError):
        env.collect_data("sensor", 10.0, aggregate)
    aggregate.assert_not_called()
    assert (
        not env._data_collection_callbacks
    ), "Cancellation removes the callback"


def test_aggregation_failure_removes_the_callback(collector: Any) -> None:
    """A rejected measurement cannot leave a live collection callback."""
    env, _ = collector

    def reject(samples: list[Any]) -> None:
        raise ValueError("no usable samples")

    with pytest.raises(ValueError, match="no usable samples"):
        env.collect_data("sensor", 0.1, reject)
    assert not env._data_collection_callbacks, "Clean up before aggregating"


@pytest.mark.parametrize(
    "duration", [-1, 0, float("nan"), float("inf"), True, "1"]
)
def test_invalid_duration_cannot_start_collection(
    collector: Any, duration: Any
) -> None:
    """Reject durations that cannot describe a finite collection interval."""
    env, _ = collector
    with pytest.raises(ValueError, match="duration"):
        env.collect_data("sensor", duration, len)


@pytest.mark.parametrize("aggregate", [lambda _: 1.0, lambda _: None])
def test_reset_aggregation_must_return_named_metrics(
    collector: Any, aggregate: Callable
) -> None:
    """A reset command needs named values to store and log its result."""
    env, _ = collector
    command = FlowGamesCmd(
        "data_collection", {"topic": "sensor", "duration": 0.1, "fn": aggregate}
    )
    with pytest.raises(TypeError, match="dict"):
        env._execute_local_command(command, step_idx=0)
    assert env.state.extra == {"kept": 7}, "Do not save an invalid aggregation"

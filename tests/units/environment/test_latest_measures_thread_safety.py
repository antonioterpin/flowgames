"""Thread-safety tests for FlowGamesEnvironment.latest_measurements updates.

Stress tests the environment callback path (on_topic) under concurrent
delivery. ``update_latest_measure`` is a read-copy-rebind: it copies
``latest_measurements`` into a fresh dict, adds one key, and rebinds an
immutable state. Without ``state_lock`` serializing that sequence, two
writers can copy the same snapshot and one writer's key silently vanishes
(a lost update). The test delivers a distinct topic key per write and
asserts every key survives.
"""

import sys
import threading
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest

import flowgames.environment.env as env_module
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from flowgames.environment.finite_state_machine import FlowGamesFSM
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.types import ObservationValue
from tests.support.null_logger import NullLogger

# Concurrency stress parameters: enough contending writers, writes, and
# rounds to make a lost update near-certain without state_lock, while
# staying cheap (scalar payloads, not multi-MB matrices).
_N_WRITERS = 16
_WRITES_PER_WRITER = 25
_ROUNDS = 3


class NullFSM(FlowGamesFSM):
    """FSM stub that only satisfies the on_topic code path."""

    def __init__(self) -> None:
        """Initialize NullFSM."""
        pass

    def on_observation_received(self, topic: str) -> list[Any]:
        """No-op observation received handler."""
        return []


def _build_stub_env(
    env_name: str, topics: list[str], agents_cfg: Any
) -> FlowGamesEnvironment:
    """Construct a bare FlowGamesEnvironment with only what on_topic needs."""
    env = FlowGamesEnvironment.__new__(FlowGamesEnvironment)
    env.name = env_name
    env.topic_filters = {}
    env._episode_transition = threading.Event()
    env._closing = threading.Event()
    env._rpc_calls_drained = threading.Condition()
    env._rpc_calls_active = 0
    env._last_on_topic_time = {topic: None for topic in topics}
    env._last_on_topic_time_locks = {
        topic: threading.Lock() for topic in topics
    }
    env.state_lock = threading.Lock()
    env.state = FlowGamesEnvironmentState.initialize(agents_cfg)
    env.fsm = NullFSM()
    # Avoid any logging side-effects during the hot path.
    env._sanitize_log_dict = lambda values: {}  # type: ignore[method-assign]
    env._log = lambda **_: None  # type: ignore[method-assign]
    return env


def test_latest_measurements_concurrent_writes_do_not_lose_keys(
    make_agents_config: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent on_topic writers must not lose each other's keys.

    ``update_latest_measure`` copies the current measurement dict and
    rebinds the state (read-copy-rebind). Writer threads each deliver a
    distinct set of topic keys through on_topic(); afterwards every key
    must be present in ``state.latest_measurements``. Without
    ``env.state_lock`` serializing the copy+rebind, concurrent writers copy
    the same snapshot and drop each other's keys, so this assertion fails
    (verified by replacing the lock with a no-op context manager).
    """
    env_name = "test-env"
    agents_cfg = make_agents_config(sync_actions=False, sync_obs=True)
    monkeypatch.setattr(
        env_module,
        "loggers",
        {
            env_name: Loggers(
                summary=NullLogger(),
                episode=NullLogger(),
            )
        },
        raising=True,
    )

    old_switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for r in range(_ROUNDS):
            topics_by_writer = [
                [f"obs-{i}-{k}" for k in range(_WRITES_PER_WRITER)]
                for i in range(_N_WRITERS)
            ]
            all_topics = [t for ts in topics_by_writer for t in ts]
            env = _build_stub_env(env_name, all_topics, agents_cfg)

            start = threading.Barrier(_N_WRITERS)
            errors: list[str] = []

            def writer(
                env: FlowGamesEnvironment,
                topics: list[str],
                start: threading.Barrier,
                errors: list[str],
                r: int,
            ) -> None:
                try:
                    start.wait(timeout=5)
                    for topic in topics:
                        FlowGamesEnvironment.on_topic(
                            env, topic, np.float32(1.0)
                        )
                except Exception as e:
                    errors.append(f"Round {r}, writer of {topics[0]}: {e}")

            threads = [
                threading.Thread(
                    target=writer, args=(env, ts, start, errors, r)
                )
                for ts in topics_by_writer
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=20)
                if t.is_alive():
                    errors.append(f"Round {r}: writer thread did not finish.")

            assert errors == [], "Errors:\n" + "\n".join(errors)

            missing = sorted(
                set(all_topics) - set(env.state.latest_measurements)
            )
            assert not missing, (
                f"Round {r}: {len(missing)}/{len(all_topics)} topic keys "
                "were lost by concurrent read-copy-rebind updates -- "
                "state_lock failed to serialize update_latest_measure. "
                f"First missing: {missing[:10]}"
            )
    finally:
        sys.setswitchinterval(old_switch)


def test_full_arrays_skip_duplicate_environment_measurement_logs() -> None:
    """Camera arrays stay in state but are logged by their component only."""
    assert not FlowGamesEnvironment._should_log_measurement(
        np.zeros((2, 256, 256), dtype=np.uint8)
    ), "an image pair is logged by the camera node, not by the environment"
    assert not FlowGamesEnvironment._should_log_measurement(
        np.zeros((16, 16, 2), dtype=np.float32)
    ), "a flow field is logged by the camera node, not by the environment"
    assert FlowGamesEnvironment._should_log_measurement(
        np.array([1.0])
    ), "a scalar-sized array is a measurement the environment must log"
    assert FlowGamesEnvironment._should_log_measurement(
        1.0
    ), "a plain float is a measurement the environment must log"
    # The predicate documents mappings as logged sample-for-sample, but
    # ``ObservationValue`` names only scalars and arrays, so the mapping
    # case has to be cast past the alias to be exercised at all.
    assert FlowGamesEnvironment._should_log_measurement(
        cast(ObservationValue, {"speed": 10.0})
    ), "a measurement mapping must still be logged by the environment"

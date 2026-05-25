"""Thread-safety tests for FlowGamesEnvironment.latest_measurements updates.

Stress tests the environment callback path (on_topic) under concurrent
delivery to detect torn / partially-updated matrices in
state.latest_measurements.
"""

# ruff: noqa: N803, N806, PLC0415, PLR0915

import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

from flowgames.environment.env import FlowGamesEnvironment, Loggers
from flowgames.environment.finite_state_machine import FlowGamesFSM
from flowgames.environment.state import FlowGamesEnvironmentState


class NullFSM(FlowGamesFSM):
    """FSM stub that only satisfies the on_topic code path."""

    def __init__(self) -> None:
        """Initialize NullFSM."""
        pass

    def on_observation_received(self, topic: str) -> list[Any]:
        """No-op observation received handler."""
        return []


class NullLogger:
    """Logger stub to avoid contention and noise."""

    def info(self, *_: Any, **__: Any) -> None:
        """No-op."""
        return

    def debug(self, *_: Any, **__: Any) -> None:
        """No-op."""
        return

    def warning(self, *_: Any, **__: Any) -> None:
        """No-op."""
        return

    def error(self, *_: Any, **__: Any) -> None:
        """No-op."""
        return

    def scalar(self, *_: Any, **__: Any) -> None:
        """No-op."""
        return


def _build_stub_env(
    env_name: str, topic: str, sync_obs_cfg: Any
) -> FlowGamesEnvironment:
    """Construct a bare FlowGamesEnvironment with only what on_topic needs."""
    env = FlowGamesEnvironment.__new__(FlowGamesEnvironment)
    env.name = env_name
    env.topic_filters = {}
    env._episode_transition = threading.Event()
    env._last_on_topic_time = {topic: None}
    env._last_on_topic_time_locks = {topic: threading.Lock()}
    env.state_lock = threading.Lock()
    env.state = FlowGamesEnvironmentState.initialize(sync_obs_cfg)
    env.fsm = NullFSM()
    # Avoid any logging side-effects during the hot path.
    env._sanitize_log_dict = lambda values: {}  # type: ignore[method-assign]
    env._log = lambda **_: None  # type: ignore[method-assign]
    return env


@pytest.mark.parametrize("H,W", [(512, 512), (1024, 1024), (2048, 2048)])
def test_latest_measurements_concurrent_writes_never_produce_torn_arrays(
    sync_obs_cfg: Any,
    monkeypatch: pytest.MonkeyPatch,
    H: int,
    W: int,
) -> None:
    """Concurrent on_topic writers must not expose partially-updated matrices.

    Multiple writer threads call on_topic() on the same topic key with HxW
    constant matrices. A reader thread continuously checks that no matrix
    contains mixed values (indicating a torn / partially-written array).
    """
    import flowgames.environment.env as env_module

    ENV_NAME = "test-env"
    monkeypatch.setattr(
        env_module,
        "loggers",
        # test logger stub passed where GogglesLogger is expected
        {
            ENV_NAME: Loggers(
                general=NullLogger(),  # pyright: ignore[reportArgumentType]
                episode=NullLogger(),  # pyright: ignore[reportArgumentType]
            )
        },
        raising=True,
    )

    old_switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        rounds = 5
        n_writers = 16
        iters_per_writer = 20

        topic = "obs1"

        for r in range(rounds):
            env = _build_stub_env(ENV_NAME, topic, sync_obs_cfg)

            start = threading.Barrier(n_writers + 1)
            stop = threading.Event()
            errors: list[str] = []

            def writer(i: int) -> None:
                try:
                    start.wait(timeout=5)
                    val = np.int32(i + 1)
                    for _ in range(iters_per_writer):
                        data = np.full((H, W), val, dtype=np.int32)
                        FlowGamesEnvironment.on_topic(env, topic, data)
                        time.sleep(0)
                except Exception as e:
                    errors.append(f"Round {r}, writer {i}: {e}")
                    stop.set()

            def reader() -> None:
                try:
                    while not stop.is_set():
                        lm = getattr(env.state, "latest_measurements", None)
                        if not isinstance(lm, dict):
                            continue
                        arr = lm.get(topic, None)
                        if arr is None or not isinstance(arr, np.ndarray):
                            continue
                        if arr.size == 0:
                            continue

                        mn = int(arr.min())
                        mx = int(arr.max())
                        if mn != mx:
                            errors.append(
                                f"Round {r}: torn matrix for {topic}: "
                                f"min={mn}, max={mx}"
                            )
                            stop.set()
                            return
                        time.sleep(0)
                except Exception as e:
                    errors.append(f"Round {r}, reader: {e}")
                    stop.set()

            threads = [
                threading.Thread(target=writer, args=(i,))
                for i in range(n_writers)
            ]
            t_reader = threading.Thread(target=reader)

            t_reader.start()
            for t in threads:
                t.start()
            start.wait(timeout=5)

            for t in threads:
                t.join(timeout=20)
                if t.is_alive():
                    stop.set()
                    errors.append(f"Round {r}: writer thread did not finish.")

            stop.set()
            t_reader.join(timeout=5)
            if t_reader.is_alive():
                errors.append(f"Round {r}: reader thread did not finish.")

            assert errors == [], "Errors:\n" + "\n".join(errors)

    finally:
        sys.setswitchinterval(old_switch)

"""Tests for FlowGamesEnvironment._wait_for_done_flag_delivery.

The wait is condition-driven: ``get_obs``/``perform_action`` call
``notify_all()`` on ``_done_flags_condition`` as soon as an agent is seen, so
the loop only needs a coarse timeout to re-check the deadline and re-emit the
periodic "still missing" log. A short poll interval here turns every episode
boundary and every shutdown into a multi-second busy-spin on a core, so the
timeout handed to ``Condition.wait`` is asserted explicitly.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest

import flowgames.environment.env as env_module
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from tests.support.null_logger import NullLogger

_ENV_NAME = "test-env"

# A condition wait shorter than this is a poll, not a wait: at 10us the loop
# wakes ~100k times per second for the whole DONE_FLAG_DELIVERY_TIMEOUT_S
# budget. Any sane notify-driven timeout is orders of magnitude above it.
_MIN_SANE_WAIT_S = 1e-3


class RecordingCondition:
    """Condition wrapper that records the timeouts it is asked to wait for.

    ``wait`` runs ``on_wait`` (which the test uses to make progress) instead of
    blocking, so the loop under test terminates deterministically and without
    real threads.
    """

    def __init__(self, on_wait: Any, *, sleep: bool = False) -> None:
        """Store the progress callback and start with no recorded waits."""
        self._lock = threading.RLock()
        self.timeouts: list[float | None] = []
        self._on_wait = on_wait
        self._sleep = sleep

    def __enter__(self) -> bool:
        """Acquire the underlying lock."""
        return self._lock.__enter__()

    def __exit__(self, *exc: Any) -> None:
        """Release the underlying lock."""
        self._lock.__exit__(*exc)

    def wait(self, timeout: float | None = None) -> bool:
        """Record ``timeout``, optionally burn it, then let the test advance."""
        self.timeouts.append(timeout)
        if self._sleep and timeout:
            time.sleep(timeout)
        self._on_wait()
        return True


def _stub_env(condition: RecordingCondition) -> Any:
    """Bare env exposing only what _wait_for_done_flag_delivery touches.

    Returned as ``Any``: the stub deliberately carries fakes where the real
    class declares an ``AgentsConfig`` and a ``threading.Condition``, and the
    method under test is invoked unbound.
    """
    env = cast(Any, FlowGamesEnvironment.__new__(FlowGamesEnvironment))
    env.name = _ENV_NAME
    env.agents_config = SimpleNamespace(agents={"A": object()})
    env._done_flags_condition = condition
    return env


@pytest.fixture(autouse=True)
def _null_loggers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence the env's module-level loggers for this test module."""
    monkeypatch.setattr(
        env_module,
        "loggers",
        {_ENV_NAME: Loggers(summary=NullLogger(), episode=NullLogger())},
        raising=True,
    )


def test_done_flag_wait_does_not_poll() -> None:
    """The wait must block on the condition, not spin at the poll interval.

    ``notify_all`` from the observation path is what actually wakes this loop,
    so the timeout exists only to re-check the deadline. Handing
    ``POLLING_TIME_S`` (10us) to ``wait`` pegs a core at ~100 kHz for up to
    ``DONE_FLAG_DELIVERY_TIMEOUT_S`` at every episode boundary and shutdown.
    """
    seen: set[str] = set()
    condition = RecordingCondition(lambda: seen.add("A"))
    env = _stub_env(condition)
    env._episode_done_seen_agents = seen

    FlowGamesEnvironment._wait_for_done_flag_delivery(env, done_flag="episode")

    assert condition.timeouts, "The loop must wait on the condition."
    too_short = [t for t in condition.timeouts if (t or 0.0) < _MIN_SANE_WAIT_S]
    assert not too_short, (
        "Condition.wait was given a poll-length timeout "
        f"({too_short}); the done-flag wait is notify-driven and must not "
        "spin. Timeouts seen: " + repr(condition.timeouts)
    )


def test_done_flag_wait_timeout_never_overshoots_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each wait is clamped to the remaining budget, so the deadline holds.

    With an agent that never reports, the loop must give up at
    ``DONE_FLAG_DELIVERY_TIMEOUT_S`` rather than sleep past it, which is what
    the ``min(..., wait_remaining)`` clamp buys.
    """
    budget = 0.05
    monkeypatch.setattr(
        env_module, "DONE_FLAG_DELIVERY_TIMEOUT_S", budget, raising=True
    )
    condition = RecordingCondition(lambda: None, sleep=True)
    env = _stub_env(condition)
    env._shutdown_done_seen_agents = set()

    start = time.perf_counter()
    FlowGamesEnvironment._wait_for_done_flag_delivery(env, done_flag="shutdown")
    elapsed = time.perf_counter() - start

    assert condition.timeouts, "The loop must wait on the condition."
    assert all((t or 0.0) <= budget for t in condition.timeouts), (
        "A wait longer than the remaining budget overshoots the deadline: "
        + repr(condition.timeouts)
    )
    # Generous upper bound: this asserts the loop gives up, not its latency.
    assert elapsed < 10 * budget, (
        f"Wait ran {elapsed:.3f}s against a {budget:.3f}s deadline; the "
        "timeout is no longer bounded by the remaining budget."
    )


def test_done_flag_wait_returns_immediately_without_agents() -> None:
    """No configured agents means nothing to wait for."""
    condition = RecordingCondition(
        lambda: pytest.fail("Must not wait without configured agents.")
    )
    env = _stub_env(condition)
    env.agents_config = SimpleNamespace(agents={})
    env._episode_done_seen_agents = set()

    FlowGamesEnvironment._wait_for_done_flag_delivery(env, done_flag="episode")

    assert (
        condition.timeouts == []
    ), f"Nothing to wait for, yet it waited: {condition.timeouts}"

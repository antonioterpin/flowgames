"""Tests for the default post-episode agent-readiness barrier."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, cast

import pytest

import flowgames.environment.env as env_module
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from tests.support.null_logger import NullLogger

_ENV_NAME = "episode-readiness-env"


def _stub_env(*agents: str) -> Any:
    env = cast(Any, FlowGamesEnvironment.__new__(FlowGamesEnvironment))
    env.name = _ENV_NAME
    env.agents_config = SimpleNamespace(
        agents={agent: None for agent in agents}
    )
    env.state = SimpleNamespace(
        processes={agent: SimpleNamespace(running=True) for agent in agents}
    )
    env._episode_transition = threading.Event()
    env._episode_transition.set()
    env._episode_done_seen_agents = set()
    env._shutdown_done_seen_agents = set()
    env._done_flags_condition = threading.Condition()
    env._episode_ready_agents = set()
    env._episode_ready_condition = threading.Condition()
    env._shutdown_requested = threading.Event()
    env._closing = threading.Event()
    env._rpc_calls_drained = threading.Condition()
    env._rpc_calls_active = 0
    env._last_on_topic_time_locks = {}
    env._log = lambda **_kwargs: None
    return env


@pytest.fixture(autouse=True)
def _null_loggers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        env_module,
        "loggers",
        {_ENV_NAME: Loggers(summary=NullLogger(), episode=NullLogger())},
    )


def _poll(env: Any, agent: str) -> dict:
    return FlowGamesEnvironment.get_obs(env, agent)


def _start_readiness_wait(
    env: Any,
) -> tuple[threading.Thread, threading.Event]:
    complete = threading.Event()
    thread = threading.Thread(
        target=lambda: (
            FlowGamesEnvironment._wait_for_episode_readiness(env),
            complete.set(),
        )
    )
    thread.start()
    return thread, complete


def test_first_poll_delivers_done_and_second_marks_ready() -> None:
    """Done delivery and readiness require two distinct transition polls."""
    env = _stub_env("A")
    feedback = _poll(env, "A")
    assert feedback["episode_done"] is True, "The first poll must deliver done."
    assert env._episode_done_seen_agents == {
        "A"
    }, "The first poll must record done delivery."
    assert (
        env._episode_ready_agents == set()
    ), "The first poll must not mark the agent ready."
    _poll(env, "A")
    assert env._episode_ready_agents == {
        "A"
    }, "The second poll must mark the agent ready."


def test_all_agents_must_poll_again_before_barrier_releases() -> None:
    """Done delivery and readiness are separate all-agent barriers."""
    env = _stub_env("A", "B")
    _poll(env, "A")
    _poll(env, "B")
    thread, complete = _start_readiness_wait(env)
    _poll(env, "A")
    _poll(env, "A")
    assert not complete.wait(
        0.05
    ), "The barrier must wait for every configured agent."
    _poll(env, "B")
    assert complete.wait(1.0), "The barrier must release after all agents poll."
    thread.join(1.0)


def test_startup_preparation_clears_readiness_without_waiting() -> None:
    """Setup starts fresh and does not run the post-done readiness barrier."""
    env = _stub_env("A")
    env._episode_ready_agents.add("A")
    env._wait_for_episode_readiness = pytest.fail
    FlowGamesEnvironment._prepare_episode_transition(
        env, wait_for_done_delivery=False
    )
    assert (
        env._episode_ready_agents == set()
    ), "Startup preparation must clear stale readiness."


def test_dead_required_agent_fails_closed() -> None:
    """A dead configured agent prevents the next episode from starting."""
    env = _stub_env("A")
    env.state.processes["A"].running = False
    with pytest.raises(RuntimeError, match="A"):
        FlowGamesEnvironment._wait_for_episode_readiness(env)


def test_shutdown_releases_readiness_wait() -> None:
    """Shutdown wakes and exits a currently blocked readiness wait."""
    env = _stub_env("A")
    thread, complete = _start_readiness_wait(env)
    env._shutdown_requested.set()
    with env._episode_ready_condition:
        env._episode_ready_condition.notify_all()
    assert complete.wait(1.0), "Shutdown must release the readiness wait."
    thread.join(1.0)

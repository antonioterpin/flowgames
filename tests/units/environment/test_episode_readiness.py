"""Tests for startup and post-episode agent-readiness barriers."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import flowgames.environment.env as env_module
from flowgames.dashboard import app as app_mod
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from flowgames.environment.types import FlowGamesCmd
from tests.support.null_logger import NullLogger

_ENV_NAME = "episode-readiness-env"


def _stub_env(*agents: str) -> Any:
    env = cast(Any, FlowGamesEnvironment.__new__(FlowGamesEnvironment))
    env.name = _ENV_NAME
    env.agents_config = SimpleNamespace(
        agents={agent: None for agent in agents}
    )
    env.process_configs = {agent: {"type": "agent"} for agent in agents}
    env.state = SimpleNamespace(
        processes={agent: SimpleNamespace(running=True) for agent in agents}
    )
    env._episode_transition = threading.Event()
    env._episode_transition.set()
    env._startup_transition = False
    env._episode_done_seen_agents = set()
    env._shutdown_done_seen_agents = set()
    env._done_flags_condition = threading.Condition()
    env._reset_steps = {}
    env.command_topics = {}
    env.reset_spec = []
    env._episode_ready_agents = set()
    env._episode_ready_condition = threading.Condition()
    env._shutdown_requested = threading.Event()
    env._closing = threading.Event()
    env._rpc_calls_drained = threading.Condition()
    env._rpc_calls_active = 0
    env._last_on_topic_time_locks = {}
    env._log = lambda **_kwargs: None
    env.gc_off_during_episodes = False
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


def _prepare_startup(env: Any) -> None:
    """Prepare a stub environment for episode-0 observation readiness.

    Args:
        env: Stub FlowGames environment to place in its startup transition.

    Returns:
        None.
    """
    FlowGamesEnvironment._prepare_episode_transition(
        env, wait_for_done_delivery=False, startup_transition=True
    )


def _configure_setup(
    env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event]:
    """Add the minimal collaborators needed to exercise setup ordering.

    Args:
        env: Stub FlowGames environment to configure for ``setup()``.
        monkeypatch: Fixture isolating process registration.

    Returns:
        Events indicating reset completion and start-episode dispatch.
    """
    reset_complete = threading.Event()
    start_dispatched = threading.Event()
    env.current_episode_number = 0
    env.state_lock = threading.Lock()
    env._create_process = lambda name: MagicMock(running=True, pid=123)
    env.state.add_process = lambda *_args, **_kwargs: env.state
    monkeypatch.setattr(
        env_module.pids, "register", lambda *_args, **_kwargs: None
    )
    env._t0_episode = None
    env._log_lifecycle_banner = lambda *_args, **_kwargs: None
    env._wait_for_initial_components = lambda: 0.0
    env.reset = reset_complete.set
    env._dispatch_component_command = (
        lambda *, cmd, wait_for_ready: start_dispatched.set()
    )
    return reset_complete, start_dispatched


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


def test_startup_preparation_clears_stale_readiness() -> None:
    """Startup preparation opens a fresh observation-readiness window."""
    env = _stub_env("A")
    env._episode_ready_agents.add("A")
    _prepare_startup(env)
    assert (
        env._episode_ready_agents == set()
    ), "Startup preparation must clear stale readiness."
    assert env._startup_transition, "Startup preparation must set startup mode."


def test_one_startup_poll_marks_ready_without_delivering_done() -> None:
    """One startup poll records readiness without inventing episode done."""
    env = _stub_env("A")
    _prepare_startup(env)

    feedback = _poll(env, "A")

    assert feedback["ready"] is False, "Startup feedback must remain blocked."
    assert feedback["observation"] is None, "Startup must not return an obs."
    assert feedback["reward"] is None, "Startup must not return a reward."
    assert (
        feedback["episode_done"] is False
    ), "Startup must not fabricate a previous episode-done signal."
    assert feedback["run_done"] is False, "Startup must not end the run."
    assert env._episode_ready_agents == {
        "A"
    }, "The first startup poll must mark the agent ready."
    assert (
        env._episode_done_seen_agents == set()
    ), "Startup polling must not modify done-delivery tracking."


def test_startup_waits_for_every_agent_and_keeps_early_polls() -> None:
    """Polls before the wait count, but every configured agent is required."""
    env = _stub_env("A", "B")
    _prepare_startup(env)
    _poll(env, "A")

    thread, complete = _start_readiness_wait(env)
    assert not complete.wait(
        0.05
    ), "Startup readiness must wait for every configured agent."

    _poll(env, "B")
    assert complete.wait(
        1.0
    ), "The early A poll and later B poll must satisfy startup readiness."
    thread.join(1.0)


def test_setup_does_not_start_episode_zero_before_agent_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setup keeps the episode clock and start command behind readiness."""
    env = _stub_env("A", "B")
    reset_complete, start_dispatched = _configure_setup(env, monkeypatch)
    setup_complete = threading.Event()
    thread = threading.Thread(
        target=lambda: (
            FlowGamesEnvironment.setup(env),
            setup_complete.set(),
        )
    )
    thread.start()
    assert reset_complete.wait(1.0), "Setup must complete reset before waiting."

    _poll(env, "A")
    assert not setup_complete.wait(
        0.05
    ), "Setup must remain blocked until every agent polls."
    assert (
        env._t0_episode is None
    ), "The episode clock must remain unset during agent initialization."
    assert (
        not start_dispatched.is_set()
    ), "start_episode must not be dispatched before startup readiness."

    _poll(env, "B")
    assert setup_complete.wait(1.0), "All agent polls must release setup."
    thread.join(1.0)
    assert (
        env._t0_episode is not None
    ), "The episode clock must be created after readiness completes."
    assert (
        start_dispatched.is_set()
    ), "start_episode must be dispatched after readiness completes."


def test_repeated_startup_polls_are_idempotent() -> None:
    """Repeated startup polls leave one readiness record and no done record."""
    env = _stub_env("A")
    _prepare_startup(env)

    first = _poll(env, "A")
    second = _poll(env, "A")

    assert first == second, "Repeated startup polls must return equal feedback."
    assert env._episode_ready_agents == {
        "A"
    }, "Repeated polls must retain one readiness-set entry."
    assert (
        env._episode_done_seen_agents == set()
    ), "Repeated startup polls must not record done delivery."


def test_empty_startup_readiness_returns_immediately() -> None:
    """An environment without configured agents has no startup wait."""
    env = _stub_env()
    _prepare_startup(env)

    FlowGamesEnvironment._wait_for_episode_readiness(env)

    assert (
        env._episode_ready_agents == set()
    ), "Empty startup readiness must not synthesize agent records."


def test_setup_with_no_agents_starts_episode_zero_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty agent configuration does not stall setup's readiness barrier."""
    env = _stub_env()
    reset_complete, start_dispatched = _configure_setup(env, monkeypatch)

    FlowGamesEnvironment.setup(env)

    assert reset_complete.is_set(), "Setup must still reset its components."
    assert (
        env._t0_episode is not None
    ), "Empty-agent setup must create the episode clock."
    assert (
        start_dispatched.is_set()
    ), "Empty-agent setup must dispatch start_episode immediately."


def test_resume_clears_startup_and_transition_together() -> None:
    """Resuming episode 0 clears both pieces of transition state."""
    env = _stub_env("A")
    _prepare_startup(env)

    FlowGamesEnvironment._resume_episode_transition(env)

    assert not env._startup_transition, "Resume must clear startup mode."
    assert (
        not env._episode_transition.is_set()
    ), "Resume must clear the episode-transition event."


@pytest.mark.parametrize("missing", [False, True], ids=["stopped", "missing"])
def test_dead_required_agent_fails_closed(missing: bool) -> None:
    """A dead configured agent prevents the next episode from starting."""
    env = _stub_env("A")
    if missing:
        del env.state.processes["A"]
    else:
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


@pytest.mark.parametrize("startup", [True, False])
def test_reset_waits_for_a_fresh_candidate_each_episode(startup: bool) -> None:
    """Each episode executes newly submitted steps between fixed commands."""
    env = _stub_env("A", "B")
    before = [(env.name, FlowGamesCmd(command="before"))]
    after = [(env.name, FlowGamesCmd(command="after"))]
    env.reset_spec = [before, {"from_agent": "A"}, {"from_agent": "B"}, after]
    observed = []
    env._execute_local_command = lambda cmd, _: observed.append(cmd.to_dict())
    for pose in ([0.1, 0.2], [-0.2, 0.3]):
        FlowGamesEnvironment._prepare_episode_transition(
            env, wait_for_done_delivery=False, startup_transition=startup
        )
        env._episode_ready_agents.update({"A", "B"})
        worker = threading.Thread(target=env.reset)
        worker.start()
        try:
            steps = [
                [(env.name, {"command": "configure", "data": {"pose": pose}})]
            ]
            assert env.prepare_episode("A", steps), "Accept complete steps"
            steps[0][0][1]["data"]["pose"] = [999]
            worker.join(0.02)
            assert worker.is_alive(), "Wait for every configured reset agent"
            assert env.prepare_episode(
                "B", []
            ), "Allow an empty reset contribution"
            worker.join(1.0)
            assert (
                not worker.is_alive()
            ), "Complete reset after both submissions"
        finally:
            env._shutdown_requested.set()
            with env._episode_ready_condition:
                env._episode_ready_condition.notify_all()
            worker.join(1.0)
            env._shutdown_requested.clear()
    assert observed == [
        {"command": "before", "data": {}},
        {"command": "configure", "data": {"pose": [0.1, 0.2]}},
        {"command": "after", "data": {}},
        {"command": "before", "data": {}},
        {"command": "configure", "data": {"pose": [-0.2, 0.3]}},
        {"command": "after", "data": {}},
    ], "Use copied submissions once per episode in configured order"
    assert env.reset_spec == [
        before,
        {"from_agent": "A"},
        {"from_agent": "B"},
        after,
    ], "Keep the reset specification reusable"


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ({}, "must be a list"),
        ([[("unknown", {"command": "move"})]], "not in command_topics"),
        ([[(_ENV_NAME, {"data": {}})]], "command.*key"),
        (
            [[(_ENV_NAME, {"command": "move", "data": []})]],
            "data must be a dict",
        ),
        ([{"from_agent": "A"}], "unknown agent"),
    ],
)
def test_invalid_reset_steps_are_rejected(steps: Any, message: str) -> None:
    """Validate all commands before accepting a candidate's reset sequence."""
    env = _stub_env("A")
    env.reset_spec = [{"from_agent": "A"}]
    with pytest.raises(ValueError, match=message):
        env.prepare_episode("A", steps)
    assert env._reset_steps == {}, "An invalid submission cannot release reset"


def test_reset_submission_requires_one_configured_agent() -> None:
    """Accept one submission per configured reset agent at each boundary."""
    env = _stub_env("A", "B")
    env.reset_spec = [{"from_agent": "A"}]
    with pytest.raises(ValueError, match="Unknown reset agent"):
        env.prepare_episode("B", [])
    env.prepare_episode("A", [])
    with pytest.raises(ValueError, match="already submitted"):
        env.prepare_episode("A", [])
    env._episode_transition.clear()
    with pytest.raises(ValueError, match="boundaries"):
        env.prepare_episode("A", [])


def test_shutdown_interrupts_a_pending_reset() -> None:
    """Shutdown releases the step wait before any reset command is sent."""
    env = _stub_env("A")
    env.reset_spec = [{"from_agent": "A"}]
    dispatched = []
    env._execute_local_command = lambda *args: dispatched.append(args)
    env._shutdown_requested.set()
    env.reset()
    assert dispatched == [], "Shutdown must prevent component movement"
    assert not env.prepare_episode("A", []), "Reject new steps after shutdown"


@pytest.mark.parametrize(
    "startup", [False, True], ids=["transition", "startup"]
)
def test_in_process_dashboard_observer_does_not_gate_readiness(
    startup: bool,
) -> None:
    """An unspawned observer cannot block managed-agent episode readiness."""
    env = _stub_env("A", "dashboard")
    del env.process_configs["dashboard"]
    del env.state.processes["dashboard"]
    if startup:
        _prepare_startup(env)
    else:
        _poll(env, "A")
    thread, complete = _start_readiness_wait(env)
    try:
        assert not complete.wait(
            0.05
        ), "Managed agents must still gate readiness."
        _poll(env, "A")
        assert complete.wait(
            1.0
        ), "The observer must not require a process or poll."
    finally:
        env._shutdown_requested.set()
        with env._episode_ready_condition:
            env._episode_ready_condition.notify_all()
        thread.join(1.0)


def test_dashboard_bootstrap_starts_observer_after_episode_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dashboard can finish setup before starting its observer."""
    env = _stub_env("dashboard")
    env.process_configs.clear()
    env.state.processes.clear()
    _configure_setup(env, monkeypatch)
    poller = MagicMock()

    def start_observer() -> None:
        assert not env._episode_transition.is_set(), "Setup must resume first."

    poller.start.side_effect = start_observer
    state = MagicMock()
    monkeypatch.setattr(
        app_mod,
        "_ctx",
        SimpleNamespace(
            env=env,
            poller=poller,
            state=state,
            plan=SimpleNamespace(components=[]),
        ),
    )

    app_mod._bootstrap_env()

    assert env._t0_episode is not None, "Setup must start episode zero."
    poller.start.assert_called_once()
    state.set_status.assert_not_called()

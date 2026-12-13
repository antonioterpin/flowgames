"""Tests for startup and post-episode agent-readiness barriers."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import flowgames.environment.env as env_module
from flowgames.dashboard import app as app_mod
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from flowgames.environment.state import (
    AgentState,
    ComponentStatus,
    FlowGamesEnvironmentState,
)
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
    env.reset_command_validators = {}
    env.agent_reset_timeout_s = 1.0
    env._episode_ready_agents = set()
    env._episode_ready_condition = threading.Condition()
    env._shutdown_requested = threading.Event()
    env._closing = threading.Event()
    env._rpc_calls_drained = threading.Condition()
    env._rpc_calls_active = 0
    env._obs_gates = {}
    env._action_gates = {}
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


@pytest.fixture
def reset_env() -> Any:
    """A live reset coordinator with an immediately acknowledging component."""
    env = _stub_env("A", "B")
    env.command_topics = {"foil": "foil.cmd"}
    env.state = FlowGamesEnvironmentState(
        agents={},
        processes=cast(
            Any,
            {
                name: SimpleNamespace(running=True)
                for name in ("A", "B", "foil")
            },
        ),
        component_status={"foil": ComponentStatus(state="ready")},
    )
    env.state_lock = threading.Lock()
    env.component_ready_timeout_s = 1.0
    env.data_collection_timeout_s = 1.0
    env.sent = []
    env.dispatched = threading.Event()

    def publish(topic: str, cmd: dict) -> None:
        env.sent.append(cmd)
        env.state = env.state.set_component_status(
            "foil", ComponentStatus(state="ready")
        )
        env.dispatched.set()

    env.publish = publish
    return env


@pytest.mark.parametrize("startup", [True, False])
def test_reset_waits_for_a_fresh_candidate_each_episode(
    startup: bool, reset_env: Any
) -> None:
    """Fixed prefixes and ready agents run before later agents submit."""
    env = reset_env
    before = [("foil", FlowGamesCmd(command="home"))]
    after = [("foil", FlowGamesCmd(command="tare"))]
    env.reset_spec = [before, {"from_agent": "A"}, {"from_agent": "B"}, after]
    for index, pose in enumerate(([0.1, 0.2], [-0.2, 0.3])):
        FlowGamesEnvironment._prepare_episode_transition(
            env, wait_for_done_delivery=False, startup_transition=startup
        )
        env.dispatched.clear()
        worker = threading.Thread(target=env.reset)
        worker.start()
        try:
            assert env.dispatched.wait(1), "Home before waiting for agent A"
            assert len(env.sent) == index * 3 + 1, "Only the fixed prefix runs"
            env.dispatched.clear()
            steps = [
                [("foil", {"command": "configure", "data": {"pose": pose}})]
            ]
            assert env.prepare_episode("A", steps), "Accept complete steps"
            steps[0][0][1]["data"]["pose"] = [999]
            assert env.dispatched.wait(
                1
            ), "Run A's commands before waiting for B"
            assert worker.is_alive(), "B's insertion still needs a submission"
            assert env.prepare_episode("B", []), "Allow an empty contribution"
            worker.join(1)
            assert (
                not worker.is_alive()
            ), "Complete reset after both submissions"
        finally:
            env._shutdown_requested.set()
            worker.join(1)
            env._shutdown_requested.clear()
    assert env.sent == [
        {"command": "home", "data": {}},
        {"command": "configure", "data": {"pose": [0.1, 0.2]}},
        {"command": "tare", "data": {}},
        {"command": "home", "data": {}},
        {"command": "configure", "data": {"pose": [-0.2, 0.3]}},
        {"command": "tare", "data": {}},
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


@pytest.mark.parametrize("command", ["stop", "start_episode", "stop_episode"])
@pytest.mark.parametrize("node", ["foil", _ENV_NAME])
def test_agents_cannot_submit_lifecycle_commands(
    reset_env: Any, command: str, node: str
) -> None:
    """Only the environment controls component and episode lifecycles."""
    env = reset_env
    env.reset_spec = [{"from_agent": "A"}]
    with pytest.raises(ValueError, match="lifecycle"):
        env.prepare_episode(
            "A",
            [[("foil", FlowGamesCmd("home")), (node, FlowGamesCmd(command))]],
        )
    assert env._reset_steps == {}, "Reject the whole submission"
    assert env.sent == [], "Validation must not dispatch commands"


@pytest.mark.parametrize(
    "duration", [-1, float("nan"), float("inf"), float("-inf"), True, "1", None]
)
def test_invalid_sleep_rejects_whole_submission(
    reset_env: Any, duration: Any
) -> None:
    """Invalid trailing commands cannot leave a partially accepted candidate."""
    env = reset_env
    env.reset_spec = [{"from_agent": "A"}]
    with pytest.raises(ValueError, match="Sleep duration"):
        env.prepare_episode(
            "A",
            [
                [
                    ("foil", FlowGamesCmd("home")),
                    (env.name, FlowGamesCmd("sleep", {"duration": duration})),
                ]
            ],
        )
    assert env._reset_steps == {}, "Reject every command in the submission"


def test_component_validator_rejects_before_execution(reset_env: Any) -> None:
    """Validate component commands before accepting the submission."""
    env = reset_env
    env.reset_spec = [{"from_agent": "A"}]

    def validate(cmd: FlowGamesCmd) -> None:
        if cmd.command != "home":
            raise ValueError("Only home is permitted")

    env.reset_command_validators = {"foil": validate}
    with pytest.raises(ValueError, match="Only home"):
        env.prepare_episode(
            "A",
            [[("foil", FlowGamesCmd("home")), ("foil", FlowGamesCmd("move"))]],
        )
    assert env._reset_steps == {}, "No partial submission may survive"
    assert env.prepare_episode(
        "A", [[("foil", FlowGamesCmd("home"))]]
    ), "Accept validated component commands"
    env.reset()
    assert len(env.sent) == 1, "Execute the accepted command"


def test_fixed_commands_are_validated_before_any_dispatch(
    reset_env: Any,
) -> None:
    """An unknown environment command fails before earlier hardware movement."""
    env = reset_env
    env.reset_spec = [
        [("foil", FlowGamesCmd("home"))],
        [(env.name, FlowGamesCmd("unknown"))],
    ]
    with pytest.raises(ValueError, match="Unknown environment command"):
        env.reset()
    assert env.sent == [], "Prevalidate the full fixed sequence"
    assert (
        env._rpc_calls_active == 0
    ), "Validation failure must release teardown"


def test_live_agent_that_never_submits_times_out(reset_env: Any) -> None:
    """A live agent cannot indefinitely block later reset steps."""
    env = reset_env
    env.agent_reset_timeout_s = 0.02
    env.reset_spec = [
        [("foil", FlowGamesCmd("home"))],
        {"from_agent": "A"},
        [("foil", FlowGamesCmd("move"))],
    ]
    with pytest.raises(RuntimeError, match="reset steps from agent 'A'"):
        env.reset()
    assert [cmd["command"] for cmd in env.sent] == [
        "home"
    ], "Run only the independent prefix"
    assert (
        env._shutdown_requested.is_set()
    ), "A timed-out reset must request cleanup"
    assert env._rpc_calls_active == 0, "Release the shutdown drain"


@pytest.mark.parametrize(
    "wait_kind", ["sleep", "component", "collection", "agent"]
)
@pytest.mark.parametrize("closing", [False, True])
def test_shutdown_interrupts_reset_waits(
    reset_env: Any,
    monkeypatch: pytest.MonkeyPatch,
    wait_kind: str,
    closing: bool,
) -> None:
    """Every active reset wait exits without dispatching remaining commands."""
    env = reset_env
    waiting = threading.Event()
    if wait_kind == "sleep":
        wait = env._shutdown_requested.wait

        def event_wait(timeout: float | None = None) -> bool:
            waiting.set()
            return wait(timeout)

        monkeypatch.setattr(env._shutdown_requested, "wait", event_wait)
        first = [(env.name, FlowGamesCmd("sleep", {"duration": 60}))]
    elif wait_kind == "agent":
        condition_wait = env._episode_ready_condition.wait

        def agent_wait(timeout: float | None = None) -> bool:
            waiting.set()
            return condition_wait(timeout)

        monkeypatch.setattr(env._episode_ready_condition, "wait", agent_wait)
        first = {"from_agent": "A"}
    else:
        sleep = env_module.time.sleep

        def sleep_once(duration: float) -> None:
            waiting.set()
            sleep(duration)

        monkeypatch.setattr(env_module.time, "sleep", sleep_once)
        if wait_kind == "component":
            env.publish = lambda topic, cmd: env.sent.append(cmd)
            first = [("foil", FlowGamesCmd("home"))]
        else:
            first = [
                (
                    env.name,
                    FlowGamesCmd(
                        "data_collection",
                        {
                            "topic": "forces",
                            "fn": lambda state, msg: (state, {}),
                        },
                    ),
                )
            ]
    env.reset_spec = [first, [("foil", FlowGamesCmd("move"))]]
    worker = threading.Thread(target=env.reset)
    worker.start()
    try:
        assert waiting.wait(1), "Reset must enter the intended wait"
        if closing:
            env._closing.set()
        else:
            env.request_shutdown()
        worker.join(1)
        assert not worker.is_alive(), "Shutdown must interrupt reset promptly"
        assert all(
            cmd["command"] != "move" for cmd in env.sent
        ), "Never dispatch later commands"
        assert not getattr(
            env, "_data_collection_callbacks", {}
        ), "Unregister cancelled collection callbacks"
        assert env._rpc_calls_active == 0, "Reset must release teardown"
    finally:
        env._shutdown_requested.set()
        worker.join(1)


def test_close_drains_inflight_reset_before_teardown(reset_env: Any) -> None:
    """A publication already in flight finishes before component teardown."""
    env = reset_env
    entered, release, teardown = (threading.Event() for _ in range(3))
    env.reset_spec = [
        [("foil", FlowGamesCmd("home")), ("foil", FlowGamesCmd("move"))]
    ]

    def publish(topic: str, cmd: dict) -> None:
        env.sent.append(cmd)
        entered.set()
        assert release.wait(2), "Release the in-flight publication"

    env.publish = publish

    def stop_after_drain(*, done_flag: str) -> None:
        teardown.set()
        raise RuntimeError("teardown reached")

    env._wait_for_done_flag_delivery = stop_after_drain
    errors = []

    def close() -> None:
        try:
            env.close()
        except RuntimeError as error:
            errors.append(str(error))

    resetter = threading.Thread(target=env.reset)
    closer = threading.Thread(target=close)
    resetter.start()
    try:
        assert entered.wait(1), "Start a reset publication"
        closer.start()
        assert not teardown.wait(0.02), "Teardown must wait for the publication"
        release.set()
        resetter.join(1)
        closer.join(1)
        assert errors == [
            "teardown reached"
        ], "Close must finish draining reset"
        assert [cmd["command"] for cmd in env.sent] == [
            "home"
        ], "No reset command may follow cancellation"
        assert env._rpc_calls_active == 0, "No reset work may survive teardown"
    finally:
        release.set()
        env._shutdown_requested.set()
        resetter.join(1)
        if closer.ident is not None:
            closer.join(1)


def test_cancelled_collection_drains_and_disables_its_callback(
    reset_env: Any,
) -> None:
    """An in-flight callback finishes before reset releases teardown."""
    env = reset_env
    entered, release, registered = (threading.Event() for _ in range(3))

    def collect(state: Any, msg: Any) -> tuple[Any, dict]:
        entered.set()
        assert release.wait(2), "Release the in-flight collection callback"
        return state, {}

    env.reset_spec = [
        [
            (
                env.name,
                FlowGamesCmd(
                    "data_collection", {"topic": "forces", "fn": collect}
                ),
            )
        ]
    ]
    wait = env._wait_for_data_collection

    def wait_registered(**kwargs: Any) -> None:
        registered.set()
        wait(**kwargs)

    env._wait_for_data_collection = wait_registered
    resetter = threading.Thread(target=env.reset)
    resetter.start()
    callback_thread = None
    try:
        assert registered.wait(1), "Register the collection callback"
        callback = env._data_collection_callbacks["forces"]
        callback_thread = threading.Thread(target=lambda: callback(1))
        callback_thread.start()
        assert entered.wait(1), "Start collecting a sample"
        env.request_shutdown()
        resetter.join(0.02)
        assert (
            resetter.is_alive()
        ), "Drain the in-flight callback before returning"
        assert (
            env._rpc_calls_active == 1
        ), "Keep teardown blocked while collecting"
        release.set()
        callback_thread.join(1)
        resetter.join(1)
        assert (
            not resetter.is_alive()
        ), "Finish cancellation after callback returns"
        assert env._rpc_calls_active == 0, "Release teardown after draining"
        entered.clear()
        env._shutdown_requested.clear()
        callback(2)
        assert not entered.is_set(), "A stale callback must remain disabled"
    finally:
        release.set()
        env._shutdown_requested.set()
        resetter.join(1)
        if callback_thread is not None:
            callback_thread.join(1)


@pytest.mark.parametrize("entrypoint", ["setup", "new_episode"])
def test_close_drains_reset_to_episode_handoff(  # noqa: PLR0915 - synchronized shutdown race
    monkeypatch: pytest.MonkeyPatch, entrypoint: str
) -> None:
    """Teardown cannot overtake startup after its last shutdown check."""
    env = _stub_env()
    _configure_setup(env, monkeypatch)
    env.state = FlowGamesEnvironmentState(agents={}).set_component_status(
        "foil", ComponentStatus(state="ready")
    )
    env.command_topics = {"foil": "foil.cmd"}
    env.max_episodes = None
    env.first_episode_number = 0
    env.fsm = MagicMock()
    env._reset_and_log_agents = lambda: None
    env._update_episodic_loggers = lambda: None
    env._wait_for_component_ready = lambda *_args, **_kwargs: None
    env._dispatch_component_command = (
        FlowGamesEnvironment._dispatch_component_command.__get__(env)
    )
    entered, release, teardown = (threading.Event() for _ in range(3))
    sent = []
    env.publish = lambda _topic, cmd: sent.append(cmd["command"])

    def pause_startup() -> None:
        entered.set()
        assert release.wait(2), "Release startup after requesting close"

    def after_drain(*, done_flag: str) -> None:
        if done_flag == "shutdown":
            teardown.set()
            raise RuntimeError("teardown reached")

    env._suspend_episode_gc = pause_startup
    env._wait_for_done_flag_delivery = after_drain
    errors = []

    def close() -> None:
        try:
            env.close()
        except RuntimeError as error:
            errors.append(str(error))

    starter = threading.Thread(target=getattr(env, entrypoint))
    closer = threading.Thread(target=close)
    starter.start()
    try:
        assert entered.wait(1), "Reach the reset-to-start handoff"
        closer.start()
        assert env._closing.wait(1), "Request teardown while startup is paused"
        assert not teardown.wait(0.02), "Drain the whole episode transition"
        release.set()
        starter.join(1)
        closer.join(1)
        assert not starter.is_alive(), "Cancel startup promptly"
        assert not closer.is_alive(), "Finish teardown after startup exits"
        assert "start_episode" not in sent, "Never start an episode after close"
        assert env._episode_transition.is_set(), "Do not resume agent RPCs"
        assert env._rpc_calls_active == 0, "Release all registered startup work"
        assert errors == [
            "teardown reached"
        ], "Close reaches component teardown"
    finally:
        release.set()
        env._shutdown_requested.set()
        starter.join(1)
        if closer.ident is not None:
            closer.join(1)


def test_completed_collection_disables_callback_before_clearing_ready(
    reset_env: Any,
) -> None:
    """A late sample cannot mark the next collection ready."""
    env = reset_env
    samples = []
    callbacks = []

    def collect(state: Any, message: int) -> tuple[Any, dict]:
        samples.append(message)
        return state.update_extra(ready=True), {"sample": message}

    wait = env._wait_for_data_collection

    def deliver_sample(**kwargs: Any) -> None:
        callback = env._data_collection_callbacks["forces"]
        callbacks.append(callback)
        callback(1)
        wait(**kwargs)

    def log(**kwargs: Any) -> None:
        if "data_collection_s" in kwargs["values"]:
            callbacks[0](2)

    env._wait_for_data_collection = deliver_sample
    env._log = log
    env.reset_spec = [
        [
            (
                env.name,
                FlowGamesCmd(
                    "data_collection", {"topic": "forces", "fn": collect}
                ),
            )
        ]
    ]
    env.reset()

    assert samples == [1], "Stop accepting samples before clearing readiness"
    assert (
        "ready" not in env.state.extra
    ), "Do not release the next collection early"
    assert (
        not env._data_collection_callbacks
    ), "Unregister the finished collection"


@pytest.mark.parametrize("final", [False, True])
def test_episode_scopes_finish_after_measurements_and_scores(
    monkeypatch: pytest.MonkeyPatch, final: bool
) -> None:
    """Both boundaries drain admitted callbacks before closing episodic runs."""
    env = _stub_env("A")
    _configure_setup(env, monkeypatch)
    env._episode_transition.clear()
    env._t0_episode = env._init_time = 0.0
    env.first_episode_number = 0
    env.max_episodes = 1 if final else None
    env._log_final_score = False
    env.state = FlowGamesEnvironmentState(
        agents={"A": AgentState(n_steps=2, cumulative_reward=6.0)}
    )
    env.agents_config.agents["A"] = SimpleNamespace(video_log={})
    env._wait_for_done_flag_delivery = lambda **_: None
    env._wait_for_episode_readiness = lambda: None
    env._update_episodic_loggers = lambda: None
    env.shutdown = lambda: None
    env.topic_filters = {}
    env._last_on_topic_time = {"sensor": None}
    env._last_on_topic_time_locks = {"sensor": threading.Lock()}
    env.fsm = MagicMock()
    env.fsm.on_observation_received.return_value = []

    entered, release = threading.Event(), threading.Event()
    calls = []

    def log(**entry: Any) -> None:
        if entry["prefix"] == "measurements":
            entered.set()
            assert release.wait(3), "Release the measurement callback."
            calls.append(("measurement", entry["values"]))
        if entry["prefix"] == "A":
            calls.append((entry["level"], entry["values"]))

    env._log = log
    monkeypatch.setattr(
        env_module.gg, "finish_scope", lambda scope: calls.append(scope)
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        measurement = executor.submit(env.on_topic, "sensor", 4.0)
        try:
            assert entered.wait(2), "Reach the in-flight measurement."
            if final:
                env.new_episode()
                assert env._shutdown_requested.is_set()
            boundary = executor.submit(env.close if final else env.new_episode)
            barrier = env._closing if final else env._episode_transition
            assert barrier.wait(2), "Reach the episode boundary."
            with pytest.raises(TimeoutError):
                boundary.result(timeout=0.05)
            assert not calls, "Keep scopes open while the callback is blocked."
        finally:
            release.set()
        assert measurement.result(timeout=2)
        boundary.result(timeout=2)

    assert calls == [
        ("measurement", {"sensor": 4.0}),
        ("summary", {"n_steps": 2, "cumulative_reward": 6.0, "score": 3.0}),
        f"flowgames.episode0.{env.name}",
        "flowgames.episode0.A",
    ]

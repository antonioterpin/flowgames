"""Tests for the spec-to-environment wiring shared by interactive runs.

``flowgames.environment.assemble`` is what the viewer demos and the
dashboard call to turn their ``ComponentSpec``/``AgentSpec`` descriptions
into the four dicts the environment wants (network, env config, agents
config, process configs), plus the port preflight and the teardown reap.
The wiring is pure, so it is pinned directly here; the preflight is
exercised against a real bound socket, and the reap against fake process
handles, since both exist to survive failures a happy path never shows.
"""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

from flowgames import pids
from flowgames.environment import assemble
from flowgames.environment.assemble import (
    INFO_TOPIC,
    AgentSpec,
    ComponentSpec,
    build_agents_config,
    build_env_config,
    build_network,
    build_process_configs,
    cmd_topic,
    collect_ports,
    force_kill_spawned,
    observation_cb_name,
    occupied_ports,
    preflight_ports,
    zero_reward,
)

_ENV = "flowgames_env"


def _vision(**extra: Any) -> ComponentSpec:
    """A vision component publishing images and flow, observing flow."""
    spec = ComponentSpec(
        name="vision",
        type="vision",
        launch_fn_name="launch_camera",
        config={"sampling_hz": 30.0},
        port=5001,
        data_topics={"image": "/vision/images", "flow": "/vision/flow"},
        observe_topics=["/vision/flow"],
    )
    for key, value in extra.items():
        setattr(spec, key, value)
    return spec


def _actuator() -> ComponentSpec:
    """An actuator component that takes an agent action."""
    return ComponentSpec(
        name="maxon",
        type="actuator",
        launch_fn_name="launch_actuator",
        config={"sampling_hz": 30.0},
        port=5002,
        data_topics={"feedback": "/maxon/feedback"},
        action_topic="/maxon/action",
    )


# ---- naming helpers ---------------------------------------------------------


def test_cmd_topic_is_the_node_scoped_command_topic() -> None:
    """The orchestration topic is per node and distinct from actions."""
    assert (
        cmd_topic("vision") == "/vision/cmd"
    ), "the command topic must be the node name under a /cmd suffix"


def test_observation_cb_name_sanitizes_a_topic_into_an_identifier() -> None:
    """Topic paths become callback names safe to use as identifiers.

    Every non-alphanumeric character maps to ``_``, so separators that
    differ only in punctuation (``/a/b`` vs ``/a-b``) do collapse onto one
    name. Real topics are ``/node/stream`` paths, which stay distinct.
    """
    name = observation_cb_name("/vision/flow")
    assert name == "on_vision_flow", f"got {name}"
    assert (
        name.isidentifier()
    ), f"an env callback name must be a valid identifier, got {name}"
    assert observation_cb_name("/vision/flow") != observation_cb_name(
        "/vision/images"
    ), "two streams of one node must get separate callbacks"


def test_zero_reward_is_zero_for_any_state() -> None:
    """Streaming runs do not optimize, so every state scores zero."""
    assert zero_reward(None) == 0.0, "a streaming run's reward must be 0.0"
    assert (
        zero_reward({"anything": 1}) == 0.0
    ), "the reward must not depend on the state"


# ---- build_network ----------------------------------------------------------


def test_build_network_lists_the_env_and_every_component_node() -> None:
    """Each spec contributes one localhost node at its declared port."""
    network = build_network([_vision(), _actuator()], _ENV, 5000)

    assert network["nodes"] == {
        _ENV: {"host": "localhost", "port": 5000},
        "vision": {"host": "localhost", "port": 5001},
        "maxon": {"host": "localhost", "port": 5002},
    }, f"every node must be declared once, got {network['nodes']}"


def test_build_network_wires_commands_to_every_component() -> None:
    """The env publishes an orchestration command to each component."""
    connections = build_network([_vision(), _actuator()], _ENV, 5000)[
        "connections"
    ]

    for name in ("vision", "maxon"):
        assert connections[_ENV][cmd_topic(name)] == [
            {"actor": name, "cb_name": "on_cmd"}
        ], f"{name} must receive orchestration commands on its own topic"


def test_build_network_wires_actions_only_where_declared() -> None:
    """A component with no action topic gets no action connection."""
    connections = build_network([_vision(), _actuator()], _ENV, 5000)[
        "connections"
    ]

    assert connections[_ENV]["/maxon/action"] == [
        {"actor": "maxon", "cb_name": "on_actuation_command"}
    ], "an acting component must be wired to its action callback"
    assert set(connections[_ENV]) == {
        "/vision/cmd",
        "/maxon/cmd",
        "/maxon/action",
    }, f"vision must get no action topic, got {list(connections[_ENV])}"


def test_build_network_honors_a_custom_action_callback() -> None:
    """``action_cb`` overrides the default actuation callback name."""
    spec = _actuator()
    spec.action_cb = "on_custom"
    connections = build_network([spec], _ENV, 5000)["connections"]

    assert connections[_ENV]["/maxon/action"] == [
        {"actor": "maxon", "cb_name": "on_custom"}
    ], "the declared callback name must be the one wired"


def test_build_network_subscribes_only_to_observed_topics() -> None:
    """Every data topic is declared; only observed ones get a subscriber."""
    connections = build_network([_vision()], _ENV, 5000)["connections"]

    assert connections["vision"][INFO_TOPIC] == [
        {"actor": _ENV, "cb_name": "on_info"}
    ], "lifecycle info must always reach the env"
    assert connections["vision"]["/vision/flow"] == [
        {"actor": _ENV, "cb_name": observation_cb_name("/vision/flow")}
    ], "an observed topic must be subscribed under its callback name"
    assert (
        connections["vision"]["/vision/images"] == []
    ), "an unobserved topic is declared but not subscribed"


# ---- build_env_config -------------------------------------------------------


def test_build_env_config_defaults_to_no_resets_and_no_limits() -> None:
    """The streaming default: run forever, reset nothing."""
    config = build_env_config(
        [_vision()],
        _ENV,
        experiment="demo",
        training_run_name="run-1",
        use_wandb=False,
    )

    assert config["reset_spec"] == [], "the default run resets nothing"
    assert (
        config["max_episodes"] is None
    ), "the default run is not episode-limited"
    assert (
        config["max_steps_per_episode"] is None
    ), "the default run is not step-limited"
    assert config["command_topics"] == {
        "vision": "/vision/cmd"
    }, f"got {config['command_topics']}"
    assert (
        config["info_topic"] == INFO_TOPIC
    ), "the env must listen on the shared info topic"


def test_build_env_config_omits_wandb_extras_when_empty() -> None:
    """An absent or empty extras dict leaves the key out entirely."""
    for extras in (None, {}):
        config = build_env_config(
            [],
            _ENV,
            experiment="demo",
            training_run_name="run-1",
            use_wandb=True,
            wandb_extras=extras,
        )
        assert (
            "wandb_extras" not in config
        ), f"empty extras ({extras!r}) must not add the key"


def test_build_env_config_copies_wandb_extras() -> None:
    """Extras are carried through as a copy, not the caller's dict."""
    extras = {"tags": ["sim"]}
    config = build_env_config(
        [],
        _ENV,
        experiment="demo",
        training_run_name="run-1",
        use_wandb=True,
        wandb_extras=extras,
    )

    assert config["wandb_extras"] == extras, "the extras must reach the config"
    assert (
        config["wandb_extras"] is not extras
    ), "the config must not alias the caller's dict"


def test_build_env_config_passes_limits_and_reset_spec_through() -> None:
    """Explicit limits and resets replace the streaming defaults."""
    config = build_env_config(
        [],
        _ENV,
        experiment="demo",
        training_run_name="run-1",
        use_wandb=False,
        max_episodes=3,
        max_steps_per_episode=10,
        reset_spec=[["stage"]],
    )

    assert config["max_episodes"] == 3, "the episode limit must carry through"
    assert (
        config["max_steps_per_episode"] == 10
    ), "the step limit must carry through"
    assert config["reset_spec"] == [["stage"]], "the reset spec must carry"


# ---- build_agents_config ----------------------------------------------------


def test_build_agents_config_is_unsynchronized_and_zero_reward() -> None:
    """Interactive runs never gate one agent on another."""
    config = build_agents_config(
        [
            AgentSpec(
                agent_id="sine",
                config={},
                obs_spec=[{"topic": "/vision/flow", "include_age": False}],
            )
        ],
        rpc_port=2422,
        server_name="flowgames_demo",
    )

    assert not config.obs_barrier, "interactive runs use no obs barrier"
    assert (
        config.env_agent_rpc_port == 2422
    ), "the RPC port must reach the agents config"
    agent = config.agents["sine"]
    assert (
        agent.reward_fn == "zero_reward"
    ), f"a streaming agent must not optimize, got {agent.reward_fn}"
    assert agent.obs_spec == [
        {"topic": "/vision/flow", "include_age": False}
    ], f"the observation spec must carry through, got {agent.obs_spec}"


def test_build_agents_config_marks_async_agents_on_both_planes() -> None:
    """An async monitor is excluded from the obs *and* action barriers."""
    config = build_agents_config(
        [
            AgentSpec(agent_id="sine", config={}),
            AgentSpec(agent_id="viewer", config={}, is_async=True),
        ],
        rpc_port=2422,
        server_name="flowgames_demo",
    )

    viewer = config.agents["viewer"]
    assert viewer.async_obs, "an async agent must be async on observations"
    assert viewer.async_actions, "an async agent must be async on actions"
    sine = config.agents["sine"]
    assert not sine.async_obs, "a sync agent must stay on the obs barrier"
    assert (
        not sine.async_actions
    ), "a sync agent must stay on the action barrier"


# ---- build_process_configs --------------------------------------------------


def test_build_process_configs_keeps_components_before_agents() -> None:
    """Components must be started before the agents that drive them."""
    procs = build_process_configs(
        [_vision(), _actuator()],
        [AgentSpec(agent_id="sine", config={})],
        default_agent_launch_fn="launch_sine",
    )

    assert list(procs) == [
        "vision",
        "maxon",
        "sine",
    ], f"components must precede agents, got {list(procs)}"


def test_build_process_configs_copies_each_component_config() -> None:
    """The process config must not alias the spec's own dict."""
    spec = _vision()
    procs = build_process_configs(
        [spec], [], default_agent_launch_fn="launch_sine"
    )

    assert (
        procs["vision"]["config"] == spec.config
    ), "the component config must carry through"
    assert (
        procs["vision"]["config"] is not spec.config
    ), "the process config must not alias the spec's dict"
    assert (
        procs["vision"]["launch_fn_name"] == "launch_camera"
    ), "the launcher key must carry through"


def test_build_process_configs_defaults_the_agent_launcher() -> None:
    """An agent with no launcher of its own takes the caller's default."""
    procs = build_process_configs(
        [],
        [
            AgentSpec(agent_id="sine", config={"rate_hz": 30.0}),
            AgentSpec(
                agent_id="viewer", config={}, launch_fn_name="launch_viewer"
            ),
        ],
        default_agent_launch_fn="launch_sine",
    )

    assert (
        procs["sine"]["launch_fn_name"] == "launch_sine"
    ), "an agent without a launcher takes the default"
    assert (
        procs["viewer"]["launch_fn_name"] == "launch_viewer"
    ), "a declared launcher wins over the default"
    assert procs["sine"]["config"] == {
        "agent_id": "sine",
        "rate_hz": 30.0,
    }, f"the agent id must be injected, got {procs['sine']['config']}"
    assert (
        procs["sine"]["type"] == "agent"
    ), "an agent process must be typed as an agent"


# ---- ports ------------------------------------------------------------------


def test_collect_ports_labels_nodes_the_rpc_and_the_extras() -> None:
    """Every port the run binds gets a label for the failure message."""
    network = build_network([_vision()], _ENV, 5000)
    agents_config = build_agents_config(
        [], rpc_port=2422, server_name="flowgames_demo"
    )

    ports = collect_ports(network, agents_config, {9925: "viewer"})

    assert ports == {
        5000: _ENV,
        5001: "vision",
        2422: "agent RPC",
        9925: "viewer",
    }, f"every bound port must be labeled, got {ports}"


def test_collect_ports_works_without_extras() -> None:
    """The extras argument is optional."""
    agents_config = build_agents_config(
        [], rpc_port=2422, server_name="flowgames_demo"
    )

    ports = collect_ports({}, agents_config)

    assert ports == {
        2422: "agent RPC"
    }, f"the RPC port alone must be labeled, got {ports}"


def test_occupied_ports_reports_a_live_listener() -> None:
    """A port with a real listener behind it counts as occupied."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("0.0.0.0", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        assert occupied_ports({port: "taken"}) == [
            port
        ], "a live listener must be reported as occupied"
    finally:
        listener.close()


def test_occupied_ports_is_empty_when_nothing_listens() -> None:
    """A free port must not be reported, or a fine run would be blocked."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("0.0.0.0", 0))
    port = probe.getsockname()[1]
    probe.close()

    assert (
        occupied_ports({port: "free"}) == []
    ), "a port with no listener must not be reported as occupied"


def test_preflight_ports_returns_quietly_when_all_are_free() -> None:
    """The happy path must not raise."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("0.0.0.0", 0))
    port = probe.getsockname()[1]
    probe.close()

    preflight_ports({port: "free"})


def test_preflight_ports_aborts_with_the_port_and_a_fix() -> None:
    """A taken port stops the run before anything is spawned."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("0.0.0.0", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        with pytest.raises(SystemExit) as excinfo:
            preflight_ports({port: "viewer"})
    finally:
        listener.close()

    message = str(excinfo.value)
    assert str(port) in message, f"the busy port must be named, got {message}"
    assert "viewer" in message, f"its label must be named, got {message}"
    assert (
        "lsof -ti tcp:$p" in message
    ), f"the message must offer the fix command, got {message}"


# ---- teardown ---------------------------------------------------------------


class _FakeProcess:
    """A portal process handle that records its kill (or refuses it)."""

    def __init__(self, pid: int | None, *, raises: bool = False) -> None:
        self.pid = pid
        self.killed = False
        self._raises = raises

    def kill(self) -> None:
        """Record the kill, or fail the way a wedged handle would."""
        self.killed = True
        if self._raises:
            raise RuntimeError("portal refused")


def _env_with(processes: dict[str, Any]) -> Any:
    """An object shaped like the env: ``env.state.processes``."""
    return SimpleNamespace(state=SimpleNamespace(processes=processes))


def test_force_kill_spawned_is_a_noop_without_processes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Nothing spawned means nothing to reap, and nothing printed."""
    force_kill_spawned(_env_with({}), tag="demo")
    force_kill_spawned(SimpleNamespace(), tag="demo")

    assert capsys.readouterr() == (
        "",
        "",
    ), "an empty reap must stay silent so the log is not noise"


def test_force_kill_spawned_kills_each_handle_and_its_tree(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both bookkeeping paths run: portal's kill and the OS-level tree."""
    reaped: list[int] = []
    monkeypatch.setattr(
        assemble, "_sigkill_tree", lambda pid, _n, **_k: reaped.append(pid)
    )
    handle = _FakeProcess(4321)

    force_kill_spawned(_env_with({"vision": handle}), tag="demo")

    assert handle.killed, "portal's own kill must still be called"
    assert reaped == [
        4321
    ], f"the recorded pid's tree must be reaped, got {reaped}"
    captured = capsys.readouterr()
    assert "reaping 1 spawned process(es)" in captured.err, "Report recovery"
    assert not captured.out, "Recovery diagnostics belong on stderr"


def test_force_kill_spawned_survives_a_refusing_handle(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A handle that raises must not stop the tree kill or the next one."""
    reaped: list[int] = []
    monkeypatch.setattr(
        assemble, "_sigkill_tree", lambda pid, _n, **_k: reaped.append(pid)
    )
    processes = {
        "vision": _FakeProcess(11, raises=True),
        "maxon": _FakeProcess(22),
    }

    force_kill_spawned(_env_with(processes), tag="demo")

    assert reaped == [
        11,
        22,
    ], f"a refusing handle must not skip any tree reap, got {reaped}"
    assert (
        "portal kill of 'vision' failed" in capsys.readouterr().err
    ), "the refusal must be reported, not swallowed"


def test_force_kill_spawned_skips_the_tree_without_a_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No recorded pid means there is no tree to reap."""
    reaped: list[int] = []
    monkeypatch.setattr(
        assemble, "_sigkill_tree", lambda pid, _n, **_k: reaped.append(pid)
    )

    force_kill_spawned(_env_with({"vision": _FakeProcess(None)}), tag="demo")

    assert reaped == [], f"a handle with no pid has no tree, got {reaped}"


class _FakePsutilProcess:
    """A psutil process whose lookups and kills follow a script."""

    def __init__(
        self,
        pid: int,
        *,
        children: list[_FakePsutilProcess] | None = None,
        children_error: BaseException | None = None,
        kill_error: BaseException | None = None,
    ) -> None:
        self.pid = pid
        self.killed = False
        self._children = children or []
        self._children_error = children_error
        self._kill_error = kill_error

    def children(self, recursive: bool = False) -> list[_FakePsutilProcess]:
        """Return the scripted descendants, or raise the scripted error."""
        assert recursive, "the reap must ask for the whole tree"
        if self._children_error is not None:
            raise self._children_error
        return list(self._children)

    def kill(self) -> None:
        """Record the kill, or raise the scripted error."""
        self.killed = True
        if self._kill_error is not None:
            raise self._kill_error


def test_sigkill_tree_kills_descendants_before_the_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole tree dies, children first, so nothing is re-parented."""
    child = _FakePsutilProcess(2)
    root = _FakePsutilProcess(1, children=[child])
    monkeypatch.setattr(assemble.psutil, "Process", lambda _pid: root)

    assemble._sigkill_tree(1, "vision", tag="demo")

    assert child.killed, "a descendant must be killed"
    assert root.killed, "the root must be killed"


def test_sigkill_tree_returns_when_the_process_is_already_gone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An exited pid is the normal case, not an error worth printing."""

    def _gone(_pid: int) -> _FakePsutilProcess:
        raise psutil.NoSuchProcess(1)

    monkeypatch.setattr(assemble.psutil, "Process", _gone)

    assemble._sigkill_tree(1, "vision", tag="demo")

    assert capsys.readouterr() == (
        "",
        "",
    ), "an already-exited process must not be reported as a failure"


def test_sigkill_tree_reports_an_unusable_handle(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A psutil error on lookup is reported and the reap continues."""

    def _denied(_pid: int) -> _FakePsutilProcess:
        raise psutil.AccessDenied(1)

    monkeypatch.setattr(assemble.psutil, "Process", _denied)

    assemble._sigkill_tree(1, "vision", tag="demo")

    assert (
        "accessing process 'vision' failed" in capsys.readouterr().err
    ), "an unusable handle must be reported"


def test_sigkill_tree_returns_when_the_root_exits_mid_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A teardown race between the lookup and ``children()`` is normal."""
    root = _FakePsutilProcess(1, children_error=psutil.NoSuchProcess(1))
    monkeypatch.setattr(assemble.psutil, "Process", lambda _pid: root)

    assemble._sigkill_tree(1, "vision", tag="demo")

    assert (
        not root.killed
    ), "a process that exited mid-walk needs no kill at all"


def test_sigkill_tree_still_kills_the_root_when_the_walk_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unenumerable tree must not cost us the root kill."""
    root = _FakePsutilProcess(1, children_error=psutil.AccessDenied(1))
    monkeypatch.setattr(assemble.psutil, "Process", lambda _pid: root)

    assemble._sigkill_tree(1, "vision", tag="demo")

    assert root.killed, "the root must be killed even if the walk failed"
    assert (
        "enumerating tree of 'vision' failed" in capsys.readouterr().err
    ), "the failed walk must be reported"


def test_sigkill_tree_tolerates_a_victim_that_already_exited(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Racing a victim's own exit is expected and stays silent."""
    root = _FakePsutilProcess(1, kill_error=psutil.NoSuchProcess(1))
    monkeypatch.setattr(assemble.psutil, "Process", lambda _pid: root)

    assemble._sigkill_tree(1, "vision", tag="demo")

    assert capsys.readouterr() == (
        "",
        "",
    ), "a victim that exited first is not a failure"


def test_sigkill_tree_reports_a_kill_that_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Any other kill failure is surfaced rather than swallowed."""
    root = _FakePsutilProcess(1, kill_error=RuntimeError("nope"))
    monkeypatch.setattr(assemble.psutil, "Process", lambda _pid: root)

    assemble._sigkill_tree(1, "vision", tag="demo")

    assert (
        "SIGKILL of 'vision' (pid 1) failed" in capsys.readouterr().err
    ), "a failed kill must name the process and the pid"


@pytest.mark.parametrize("portal_fails", [False, True])
def test_force_kill_preserves_record_until_os_confirms_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    portal_fails: bool,
) -> None:
    """A kill attempt and portal bookkeeping cannot prove termination."""
    monkeypatch.setenv("FLOWGAMES_PID_DIR", str(tmp_path / "pids"))
    child = subprocess.Popen(["sleep", "60"])
    try:
        path = pids.register("still-alive", pid=child.pid)
        monkeypatch.setattr(
            assemble, "_sigkill_tree", lambda *args, **kwargs: None
        )
        force_kill_spawned(
            _env_with({"vision": _FakeProcess(child.pid, raises=portal_fails)}),
            tag="test",
        )
        assert (
            child.poll() is None
        ), "The failed kill must leave the fixture alive"
        assert (
            path.exists()
        ), "The survivor's PID record must remain recoverable"
        child.kill()
        child.wait(timeout=5)
        force_kill_spawned(
            _env_with({"vision": _FakeProcess(child.pid)}), tag="test"
        )
        assert not path.exists(), "Confirmed exit permits cleanup of the record"
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


def test_agent_spec_preserves_timing_and_age_configuration() -> None:
    """The shared experiment assembler keeps opt-in observation metadata."""
    spec = AgentSpec(
        agent_id="A",
        config={},
        obs_spec=[{"topic": "sensor", "include_age": True}],
        is_async=True,
        min_obs_interval_s=0.1,
        min_action_interval_s=0.2,
        reuse_observations=True,
    )
    config = build_agents_config([spec], rpc_port=0, server_name="test")
    agent = config.agents["A"]
    assert agent.obs_spec == [
        {"topic": "sensor", "include_age": True}
    ], "Assembly must retain age flags"
    assert agent.obs_spec is not spec.obs_spec, "Specs must remain independent"
    spec.obs_spec[0]["include_age"] = False
    assert agent.obs_spec[0]["include_age"], "Assembly must copy entry metadata"
    assert agent.min_obs_interval_s == 0.1, "Assembly must retain obs pacing"
    assert (
        agent.min_action_interval_s == 0.2
    ), "Assembly must retain action pacing"
    assert agent.reuse_observations, "Assembly must retain cached delivery"


@pytest.mark.parametrize("offset", [-1000, 1000])
def test_preflight_uses_shifted_node_and_agent_ports(
    monkeypatch: pytest.MonkeyPatch, offset: int
) -> None:
    """Preflight checks the endpoints the environment will bind."""
    monkeypatch.setenv("FLOWGAMES_PORT_OFFSET", str(offset))
    network = build_network([_vision()], _ENV, 5000)
    agents = build_agents_config([], rpc_port=2422, server_name="test")
    assert collect_ports(network, agents, {9925: "viewer"}) == {
        5000 + offset: _ENV,
        5001 + offset: "vision",
        2422 + offset: "agent RPC",
        9925: "viewer",
    }, "Shift network endpoints; keep the configured viewer port"
    assert (
        collect_ports(
            build_network([], _ENV, 0), agents.update(env_agent_rpc_port=0)
        )
        == {}
    ), "Automatic endpoints have no fixed port to check"

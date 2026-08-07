"""Tests for the dashboard web app over the environment.

The app's own responsibilities after the env rebuild: translating slider
values into normalized agent commands (and pushing them over the agents'
command RPC), serving the state snapshots, seeding the pre-env statuses,
bringing the env up in the background, and the ordered teardown (artifact
before env close, goggles last).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import portal
import pytest

from flowgames.dashboard import app as app_mod
from flowgames.dashboard.state import DashboardState
from flowgames.dashboard.wiring import DashboardPlan


class _Future:
    """A resolved portal future."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


class _FakeCommandClient:
    """Records set_command/zero_all pushes like an agent's command server."""

    def __init__(self, addr: str, **_kwargs: Any) -> None:
        self.addr = addr
        self.pushes: list[dict[str, Any]] = []
        self.zeroed = 0
        self.closed = False

    def set_command(self, payload: dict[str, Any]) -> _Future:
        self.pushes.append(payload)
        return _Future(True)

    def zero_all(self, _flag: Any) -> _Future:
        self.zeroed += 1
        return _Future(True)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_clients(monkeypatch: pytest.MonkeyPatch) -> list[_FakeCommandClient]:
    """Swap portal.Client for a recording fake; return the instances."""
    created: list[_FakeCommandClient] = []

    def _make(addr: str, **kwargs: Any) -> _FakeCommandClient:
        client = _FakeCommandClient(addr, **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(portal, "Client", _make)
    return created


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> app_mod._Ctx:
    """A fresh app context installed for the duration of one test."""
    fresh = app_mod._Ctx()
    monkeypatch.setattr(app_mod, "_ctx", fresh)
    return fresh


def _plan() -> DashboardPlan:
    plan = DashboardPlan()
    plan.norm_max = {"myactuator": {1: 1000.0}}
    plan.cap_native = {"myactuator": {1: 1000.0}}
    plan.command_ports = {"myactuator": 2431}
    return plan


# ---- agent command pushes ---------------------------------------------------


def test_set_command_pushes_to_the_actuator_agent(
    fake_clients: list[_FakeCommandClient],
) -> None:
    """One client per actuator; the payload carries the motor's sinusoid."""
    commands = app_mod._AgentCommands({"myactuator": 2431})
    ok = commands.set_command(
        "myactuator", 1, bias=0.3, amplitude=0.1, freq_hz=2.0
    )
    assert ok, "a push to a known actuator must succeed"
    assert fake_clients[0].addr.endswith(
        ":2431"
    ), "the client must dial the actuator's command port"
    assert fake_clients[0].pushes == [
        {"motor_id": 1, "bias": 0.3, "amplitude": 0.1, "freq_hz": 2.0}
    ], "the push carries the normalized sinusoid parameters"


def test_set_command_refuses_unknown_actuators(
    fake_clients: list[_FakeCommandClient],
) -> None:
    """No port, no push."""
    commands = app_mod._AgentCommands({"myactuator": 2431})
    assert not commands.set_command(
        "ghost", 1, bias=0.0, amplitude=0.0, freq_hz=0.0
    ), "an unknown actuator must be refused"
    assert fake_clients == [], "nothing may be dialed for an unknown actuator"


def test_set_command_survives_a_dead_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An RPC failure returns False instead of taking the route down."""

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise ConnectionError("agent gone")

    monkeypatch.setattr(portal, "Client", _boom)
    commands = app_mod._AgentCommands({"myactuator": 2431})
    assert not commands.set_command(
        "myactuator", 1, bias=0.0, amplitude=0.0, freq_hz=0.0
    ), "an RPC failure must surface as ok=False, not an exception"


def test_zero_all_reaches_every_agent(
    fake_clients: list[_FakeCommandClient],
) -> None:
    """The stop button zeroes every actuator's agent and reports success."""
    commands = app_mod._AgentCommands({"a": 2431, "b": 2432})
    assert commands.zero_all(), "zeroing healthy agents must succeed"
    assert [c.zeroed for c in fake_clients] == [
        1,
        1,
    ], "every actuator's agent must receive the zero"
    commands.close()
    assert all(c.closed for c in fake_clients), "close releases every client"


# ---- web routes -------------------------------------------------------------


def test_api_command_normalizes_by_the_native_max(
    ctx: app_mod._Ctx, fake_clients: list[_FakeCommandClient]
) -> None:
    """The UI speaks native units; the agent push is normalized."""
    ctx.plan = _plan()
    ctx.commands = app_mod._AgentCommands(ctx.plan.command_ports)
    client = app_mod.app.test_client()

    response = client.post(
        "/api/actuators/myactuator/1",
        json={"bias": 300.0, "amplitude": 100.0, "freq_hz": 0.5},
    )

    assert response.get_json() == {"ok": True}, "a valid push must succeed"
    push = fake_clients[0].pushes[0]
    assert push["bias"] == pytest.approx(0.3), "bias normalizes by the max"
    assert push["amplitude"] == pytest.approx(
        0.1
    ), "amplitude normalizes by the max"
    assert push["freq_hz"] == pytest.approx(0.5), "frequency is unit-free"


def test_api_command_rejects_unknown_motors(
    ctx: app_mod._Ctx, fake_clients: list[_FakeCommandClient]
) -> None:
    """A motor outside the plan cannot be commanded."""
    ctx.plan = _plan()
    ctx.commands = app_mod._AgentCommands(ctx.plan.command_ports)
    client = app_mod.app.test_client()

    response = client.post("/api/actuators/myactuator/99", json={"bias": 1.0})

    assert response.get_json()["ok"] is False, "an unknown motor must refuse"
    assert fake_clients == [], "nothing may be pushed for an unknown motor"


def test_api_stop_zeroes_through_the_agents(
    ctx: app_mod._Ctx, fake_clients: list[_FakeCommandClient]
) -> None:
    """The stop endpoint fans out zero_all over the command clients."""
    ctx.plan = _plan()
    ctx.commands = app_mod._AgentCommands(ctx.plan.command_ports)
    client = app_mod.app.test_client()

    response = client.post("/api/stop")

    assert response.get_json() == {"ok": True}, "stop must report success"
    assert fake_clients[0].zeroed == 1, "the agent must be zeroed"


def test_api_state_serves_nan_free_snapshots(ctx: app_mod._Ctx) -> None:
    """NaN never reaches the JSON layer (it blanks the whole page)."""
    state = DashboardState(torque_window=8, motor_window=8)
    state.push_torque("torque_1", float("nan"))
    state.set_status("torque_1", "ok")
    ctx.state = state
    client = app_mod.app.test_client()

    data = client.get("/api/state").get_json()

    assert (
        data["torque"]["torque_1"][0][1] is None
    ), "non-finite floats must serialize as null"
    assert data["status"] == {"torque_1": "ok"}, "statuses pass through"


def test_api_state_initial_and_incremental_cursor(ctx: app_mod._Ctx) -> None:
    """The first response is retained history; a cursor returns deltas."""
    state = DashboardState(torque_window=8, motor_window=8)
    state.push_torque("torque_1", 1.0)
    state.push_motor("maxon", 1, 10.0, 9.0)
    ctx.state = state
    client = app_mod.app.test_client()

    initial = client.get("/api/state").get_json()
    assert initial["history_id"], "the API must identify its history session"
    assert (
        len(initial["torque"]["torque_1"]) == 1
    ), "an initial request must include retained torque history"
    assert (
        len(initial["motors"]["maxon/1"]) == 1
    ), "an initial request must include retained motor history"

    boundary = initial["cursor"]
    state.push_torque("torque_1", 2.0)
    delta = client.get(f"/api/state?since={boundary}").get_json()
    assert (
        delta["history_id"] == initial["history_id"]
    ), "ordinary incremental responses must retain the history ID"
    assert [sample[1] for sample in delta["torque"]["torque_1"]] == [
        2.0
    ], "the boundary sample must not be duplicated and its successor must pass"
    assert (
        delta["motors"]["maxon/1"] == []
    ), "independent motor streams must not repeat without a new sample"

    state.push_motor("maxon", 1, 20.0, 19.0)
    next_delta = client.get(f"/api/state?since={delta['cursor']}").get_json()
    assert (
        next_delta["torque"]["torque_1"] == []
    ), "independent torque streams must not repeat without a new sample"
    assert [sample[1:] for sample in next_delta["motors"]["maxon/1"]] == [
        [20.0, 19.0]
    ], "a motor sample immediately after the cursor must not be skipped"


def test_dashboard_history_uses_observer_rate() -> None:
    """A 20-second, 10 Hz observer retains about 20 seconds, not 200."""
    assert (
        app_mod._history_window_size(20.0, 10.0) == 200
    ), "history capacity must use observer ingestion rate"


# ---- startup / shutdown -----------------------------------------------------


def test_seed_statuses_covers_off_missing_and_starting(
    ctx: app_mod._Ctx,
) -> None:
    """Disabled -> off; undetected -> missing + reason; spec'd -> starting."""
    plan = _plan()
    plan.missing = {"maxon": "no device detected"}
    plan.components = [MagicMock(name="spec")]
    plan.components[0].name = "myactuator"
    config = {"actuators": [{"name": "apisqueen", "enabled": False}]}
    state = DashboardState(torque_window=8, motor_window=8)

    app_mod._seed_statuses(config, plan, state)

    assert state.status_snapshot() == {
        "apisqueen": "off",
        "maxon": "missing: no device detected",
        "myactuator": "starting",
    }, "every pre-env state must be seeded for the frontend"


def test_bootstrap_env_reports_a_setup_failure_on_every_node(
    ctx: app_mod._Ctx,
) -> None:
    """A failed env setup lands as an error badge, not a dead page."""
    plan = _plan()
    spec = MagicMock()
    spec.name = "myactuator"
    plan.components = [spec]
    env = MagicMock()
    env.setup.side_effect = RuntimeError("bus died")
    poller = MagicMock()
    state = DashboardState(torque_window=8, motor_window=8)
    ctx.plan, ctx.env, ctx.poller, ctx.state = plan, env, poller, state

    app_mod._bootstrap_env()

    assert state.status_snapshot() == {
        "myactuator": "error: bus died"
    }, "every spec'd node must carry the setup failure"
    poller.start.assert_not_called()


def test_bootstrap_env_starts_the_poller_after_setup(
    ctx: app_mod._Ctx,
) -> None:
    """The observer starts only once the env is up."""
    ctx.plan = _plan()
    ctx.plan.components = []
    ctx.env = MagicMock()
    ctx.poller = MagicMock()
    ctx.state = DashboardState(torque_window=8, motor_window=8)

    app_mod._bootstrap_env()

    ctx.env.setup.assert_called_once()
    ctx.poller.start.assert_called_once()


def test_publish_session_artifact_requires_the_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without FLOWGAMES_USE_WANDB no artifact logger is even built."""
    monkeypatch.delenv("FLOWGAMES_USE_WANDB", raising=False)
    spy = MagicMock()
    monkeypatch.setattr(app_mod.gg, "get_logger", spy)

    app_mod._publish_session_artifact()

    spy.assert_not_called()


def test_publish_session_artifact_uploads_the_session_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """With the opt-in and a session dir, the artifact carries the path."""
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    monkeypatch.setattr(app_mod, "SESSION_STAMP", "stamp")
    session_dir = tmp_path / "results/dashboard/stamp"
    session_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    metrics = MagicMock()
    monkeypatch.setattr(app_mod.gg, "get_logger", lambda *a, **k: metrics)

    app_mod._publish_session_artifact()

    metrics.artifact.assert_called_once()
    payload = metrics.artifact.call_args.args[0]
    assert (
        payload["path"] == "results/dashboard/stamp"
    ), "the artifact must upload the session directory byte-exact"
    assert (
        payload["type"] == "dashboard-session"
    ), "the artifact type identifies dashboard sessions"
    assert (
        metrics.artifact.call_args.kwargs["async_mode"] is False
    ), "shutdown must wait for artifact delivery before closing goggles"


def test_shutdown_orders_artifact_env_and_goggles(
    ctx: app_mod._Ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Artifact before env close (handler still attached); goggles last."""
    calls: list[str] = []
    # The real teardown pins the signal handlers; the test runner's must
    # stay untouched.
    monkeypatch.setattr(app_mod.signal, "signal", lambda *_a: None)
    monkeypatch.setattr(
        app_mod,
        "_publish_session_artifact",
        lambda: calls.append("artifact"),
    )
    monkeypatch.setattr(app_mod.gg, "finish", lambda: calls.append("finish"))
    monkeypatch.setattr(
        "flowgames.environment.assemble.force_kill_spawned",
        lambda env, tag: calls.append("reap"),
    )
    env = MagicMock()
    env.request_shutdown.side_effect = lambda **_: calls.append("close")
    poller = MagicMock()
    ctx.env, ctx.poller = env, poller
    monkeypatch.setattr(app_mod._shutdown, "_done", False, raising=False)

    app_mod._shutdown()

    assert calls == [
        "artifact",
        "close",
        "reap",
        "finish",
    ], "teardown must run artifact -> env close -> reap -> goggles"
    poller.stop.assert_called_once()

    calls.clear()
    app_mod._shutdown()
    assert calls == [], "teardown must be idempotent"


def test_use_wandb_reads_the_shared_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The opt-in accepts the same spellings as the demos."""
    for value in ("1", "true", "YES"):
        monkeypatch.setenv("FLOWGAMES_USE_WANDB", value)
        assert app_mod._use_wandb(), f"'{value}' must opt in"
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "no")
    assert not app_mod._use_wandb(), "'no' must stay opted out"


def test_apply_topic_hz_override_sets_every_component_rate() -> None:
    """--topic-hz overrides all dashboard loops, independent of backend."""
    config: dict[str, Any] = {
        "torque": {"sampling_hz": 10},
        "actuators": [{"sampling_hz": 20}, {}],
        "camera": {"sampling_hz": 5},
    }

    app_mod._apply_topic_hz_override(config, 100.0)

    assert (
        config["torque"]["sampling_hz"] == 100.0
    ), "the torque loop must be overridden"
    assert [a["sampling_hz"] for a in config["actuators"]] == [
        100.0,
        100.0,
    ], "every actuator must be overridden"
    assert (
        config["camera"]["sampling_hz"] == 100.0
    ), "the camera loop must be overridden"


def test_apply_topic_hz_override_keeps_yaml_and_rejects_nonpositive() -> None:
    """None preserves YAML; invalid explicit rates fail immediately."""
    config: dict[str, Any] = {"torque": {"sampling_hz": 30}}
    app_mod._apply_topic_hz_override(config, None)
    assert (
        config["torque"]["sampling_hz"] == 30
    ), "an omitted override must preserve the YAML value"
    with pytest.raises(ValueError, match="must be positive"):
        app_mod._apply_topic_hz_override(config, 0.0)


def test_apply_capture_override_sets_disables_or_preserves_streams() -> None:
    """Positive arms both streams, zero disables, and None keeps config."""
    configured = {"image": 5.0, "flow": 7.0}
    config: dict[str, Any] = {"camera": {"log_full_s": configured}}

    app_mod._apply_capture_override(config, None)
    assert (
        config["camera"]["log_full_s"] == configured
    ), "an omitted override must preserve the configured capture periods"

    app_mod._apply_capture_override(config, 2.0)
    assert config["camera"]["log_full_s"] == {
        "image": 2.0,
        "flow": 2.0,
    }, "one CLI period must arm both capture streams"

    app_mod._apply_capture_override(config, 0.0)
    assert config["camera"]["log_full_s"] == {
        "image": None,
        "flow": None,
    }, "zero must disable both capture streams"

    app_mod._apply_capture_override({}, 2.0)  # no camera section: no crash

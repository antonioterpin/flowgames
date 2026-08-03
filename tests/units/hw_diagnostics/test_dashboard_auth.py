"""Tests for the dashboard's bind policy and mutating-route token guard.

The mutating routes (``POST /api/actuators/<name>/<id>``, ``POST
/api/stop``) spin physical motors, so when a token is configured they
demand it -- via ``Authorization: Bearer <token>`` or
``X-Dashboard-Token`` -- while every GET route stays open. Tokenless
operation is only allowed on a loopback bind: ``_validate_bind`` refuses
to start a non-loopback server without a token, so the guard-off case is
always the local single-user one.
"""

import pytest

from tests.hw_diagnostics.dashboard import app as dash
from tests.hw_diagnostics.dashboard.state import DashboardState

_TOKEN = "s3cret-token"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    """Flask test client over a minimal, token-less dashboard context."""
    monkeypatch.setattr(
        dash._ctx, "state", DashboardState(torque_window=8, motor_window=8)
    )
    monkeypatch.setattr(dash._ctx, "layout", dash._build_layout({}))
    monkeypatch.setattr(dash._ctx, "token", None)
    return dash.app.test_client()


@pytest.fixture
def token_client(client, monkeypatch: pytest.MonkeyPatch):
    """The same client with a configured token."""
    monkeypatch.setattr(dash._ctx, "token", _TOKEN)
    return client


# ---- mutating routes: token required when configured ---------------------


@pytest.mark.parametrize("path", ["/api/actuators/maxon/1", "/api/stop"])
def test_mutating_route_rejects_without_token(token_client, path) -> None:
    """With a token configured, a credential-less POST is rejected."""
    resp = token_client.post(path, json={})
    assert resp.status_code == 401, (
        f"POST {path} without a token must return 401, "
        f"got {resp.status_code}"
    )


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer wrong"},
        {"X-Dashboard-Token": "wrong"},
        {"Authorization": _TOKEN},  # right token, missing Bearer scheme
    ],
)
def test_mutating_route_rejects_bad_credentials(token_client, headers) -> None:
    """A wrong or malformed credential is rejected, not half-accepted."""
    resp = token_client.post("/api/stop", headers=headers)
    assert resp.status_code == 401, (
        f"POST /api/stop with {headers} must return 401, "
        f"got {resp.status_code}"
    )


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": f"Bearer {_TOKEN}"},
        {"X-Dashboard-Token": _TOKEN},
    ],
)
def test_mutating_route_accepts_token(token_client, headers) -> None:
    """Either accepted header form authorizes a motor command."""
    resp = token_client.post(
        "/api/actuators/maxon/1", json={"bias": 42.0}, headers=headers
    )
    assert (
        resp.status_code == 200
    ), f"POST with {headers} must be authorized, got {resp.status_code}"
    state = dash._ctx.state
    assert state is not None, "fixture must have installed a state"
    cmd = state.get_command("maxon", 1)
    assert (
        cmd.bias == 42.0
    ), f"authorized command must reach the state, got bias={cmd.bias}"


def test_get_routes_open_with_token_configured(token_client) -> None:
    """GET routes need no credential; the page inlines the token for JS."""
    resp = token_client.get("/api/state")
    assert (
        resp.status_code == 200
    ), f"GET /api/state must stay open, got {resp.status_code}"
    page = token_client.get("/")
    assert (
        page.status_code == 200
    ), f"GET / must stay open, got {page.status_code}"
    assert (
        _TOKEN.encode() in page.data
    ), "the served page must inline the token for dashboard.js"


def test_tokenless_loopback_allows_mutations(client) -> None:
    """With no token configured (loopback-only), mutating POSTs pass."""
    resp = client.post("/api/stop")
    assert resp.status_code == 200, (
        f"tokenless local mode must allow POST /api/stop, "
        f"got {resp.status_code}"
    )


# ---- startup bind policy -------------------------------------------------


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::"])
def test_non_loopback_bind_without_token_refuses_to_start(host) -> None:
    """Binding the network tokenless must abort with a clear remedy."""
    with pytest.raises(SystemExit, match="token"):
        dash._validate_bind(host, None)


@pytest.mark.parametrize(
    ("host", "token"),
    [
        ("127.0.0.1", None),
        ("localhost", None),
        ("::1", None),
        ("0.0.0.0", "some-token"),
    ],
)
def test_loopback_or_tokened_bind_starts(host, token) -> None:
    """Loopback binds may run tokenless; any bind may run with a token."""
    dash._validate_bind(host, token)  # must not raise

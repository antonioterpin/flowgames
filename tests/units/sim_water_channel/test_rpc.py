"""Round-trip tests for the channel RPC state server/client.

The pull-based sim coupling lives entirely in this RPC pair: a backend pushes
actuator commands in and pulls computed sensor values out, with no TinyROS
bus involved. These tests exercise that loop over a real portal socket.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from flowgames.sim_water_channel import rpc
from flowgames.sim_water_channel.rpc import (
    ChannelStateClient,
    ChannelStateServer,
)


def _drag_law(
    sim_params: dict[str, Any],
    actuators: dict[str, Any],
    sensors: dict[str, Any],
    state: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Toy law: torque is proportional to the (signed) actuator command."""
    cmd = actuators.get("cmd")
    if cmd is None:
        return {"torque": None}, state
    return {"torque": sim_params.get("k", 2.0) * float(cmd)}, state


@pytest.fixture
def channel_rpc(
    pick_free_port: Callable[[], int],
) -> Any:
    """Start a channel RPC server and yield a connected client."""
    server = ChannelStateServer(
        update_state_fn=_drag_law,
        sim_params={"k": 2.0},
        sensor_topics=["torque"],
        port=pick_free_port(),
    )
    server.start()
    client = ChannelStateClient(f"127.0.0.1:{server.port}")
    try:
        yield client
    finally:
        client.close()
        server.close()


def test_get_state_before_any_command_is_none(channel_rpc: Any) -> None:
    """With no actuator pushed yet, the sensor reads None (not ready)."""
    assert channel_rpc.get_state() == {
        "torque": None
    }, "Before any command the torque is not ready and reads None."


def test_push_then_pull_applies_the_law(channel_rpc: Any) -> None:
    """A pushed command flows through update_state_fn to the pulled state."""
    channel_rpc.set_actuators({"cmd": 0.5})
    assert channel_rpc.get_state() == {
        "torque": 1.0
    }, "A pushed command must flow through the law to the pulled state."


def test_latest_command_wins(channel_rpc: Any) -> None:
    """Each pull reflects the most recent pushed command."""
    channel_rpc.set_actuators({"cmd": 1.0})
    assert (
        channel_rpc.get_state()["torque"] == 2.0
    ), "The pulled state must reflect the pushed command."
    channel_rpc.set_actuators({"cmd": -0.25})
    assert (
        channel_rpc.get_state()["torque"] == -0.5
    ), "A later push must overwrite the previous command."


def test_reset_clears_remote_channel_state(channel_rpc: Any) -> None:
    """RPC reset removes the prior episode's command and sensor value."""
    channel_rpc.set_actuators({"cmd": 0.5})

    channel_rpc.reset_state()

    assert channel_rpc.get_state() == {
        "torque": None
    }, "A reset channel must not expose the previous episode's torque."


@pytest.mark.parametrize("result", [None, "not-a-state", 3])
def test_get_state_rejects_invalid_rpc_response(
    monkeypatch: pytest.MonkeyPatch, result: object
) -> None:
    """Reject a response that violates the channel RPC dictionary contract."""

    class FakeFuture:
        """A fake future for testing."""

        def result(self) -> object:
            """Return the result."""
            return result

    class FakeClient:
        """A fake client for testing."""

        def connect(self, *, timeout: float) -> bool:
            """Connect to the server."""
            return True

        def get_state(self) -> FakeFuture:
            """Get the state."""
            return FakeFuture()

    monkeypatch.setattr(
        rpc.portal, "Client", lambda *_args, **_kwargs: FakeClient()
    )
    client = ChannelStateClient("unused:0")

    with pytest.raises(RuntimeError, match="expected a dict"):
        client.get_state()

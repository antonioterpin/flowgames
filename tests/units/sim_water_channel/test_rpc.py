"""Round-trip tests for the channel RPC state server/client.

The pull-based sim coupling lives entirely in this RPC pair: a backend pushes
actuator commands in and pulls computed sensor values out, with no TinyROS
bus involved. These tests exercise that loop over a real portal socket.
"""

from __future__ import annotations

import time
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
        # These cases assert one law call per push; the ticking default
        # is covered by test_the_tick_advances_the_physics below.
        advance_on_push=True,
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


def test_the_tick_advances_the_physics_not_the_push(
    pick_free_port: Callable[[], int],
) -> None:
    """By default a push only records; the server's own tick computes.

    A law's time base is its update rate. ``resonant_drag_law`` and
    ``wake_mode`` derive their clock from an internal step counter, so
    recomputing once per push advanced that clock at the push rate --
    and with several team agents pushing concurrently, at a multiple of
    it. The bus path has always sampled on a periodic tick; this pins
    the same guarantee for the pull-based path.
    """
    calls: list[float] = []

    def counting_law(
        sim_params: dict[str, Any],
        actuators: dict[str, Any],
        sensors: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Record every law call and echo the command as torque."""
        calls.append(time.perf_counter())
        cmd = actuators.get("cmd")
        return {"torque": None if cmd is None else float(cmd)}, state

    server = ChannelStateServer(
        update_state_fn=counting_law,
        sim_params={"update_hz": 100.0},
        sensor_topics=["torque"],
        port=pick_free_port(),
    )
    assert server.update_hz == 100.0, f"got {server.update_hz}"
    server.start()
    client = ChannelStateClient(f"127.0.0.1:{server.port}")
    try:
        before = len(calls)
        for _ in range(20):  # burst of pushes inside a single tick period
            client.set_actuators({"cmd": 0.5})
        driven = len(calls) - before
        assert (
            driven <= 1
        ), f"a burst of pushes must not drive the law, got {driven} calls"

        deadline = time.perf_counter() + 5.0
        while client.get_state()["torque"] is None:
            assert time.perf_counter() < deadline, "the tick never ran"
            time.sleep(0.005)
        assert client.get_state()["torque"] == pytest.approx(
            0.5
        ), "the tick must apply the recorded command"

        # The tick is periodic, not one-shot: it keeps advancing the law
        # with no further pushes at all.
        settled = len(calls)
        time.sleep(0.1)  # >= 10 tick periods at 100 Hz
        assert (
            len(calls) > settled
        ), f"the tick must keep running without pushes, got {len(calls)}"
    finally:
        client.close()
        server.close()


def test_close_stops_the_tick(pick_free_port: Callable[[], int]) -> None:
    """A closed server runs no more physics (no thread outlives the run)."""
    calls: list[int] = []

    def counting_law(
        sim_params: dict[str, Any],
        actuators: dict[str, Any],
        sensors: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Count law calls; the value is irrelevant here."""
        calls.append(1)
        return {"torque": 0.0}, state

    server = ChannelStateServer(
        update_state_fn=counting_law,
        sim_params={"update_hz": 200.0},
        sensor_topics=["torque"],
        port=pick_free_port(),
    )
    server.start()
    deadline = time.perf_counter() + 5.0
    while not calls:
        assert time.perf_counter() < deadline, "the tick never started"
        time.sleep(0.005)
    server.close()

    settled = len(calls)
    time.sleep(0.1)  # >= 20 tick periods at 200 Hz
    assert (
        len(calls) == settled
    ), f"the tick must stop on close, got {len(calls) - settled} more calls"


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_update_hz_is_rejected(
    pick_free_port: Callable[[], int], bad: float
) -> None:
    """A non-positive or non-finite tick rate fails fast at construction."""
    with pytest.raises(ValueError, match="update_hz"):
        ChannelStateServer(
            update_state_fn=_drag_law,
            sim_params={"update_hz": bad},
            sensor_topics=["torque"],
            port=pick_free_port(),
        )

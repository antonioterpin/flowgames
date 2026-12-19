"""Real transport backpressure isolation and bounded lifecycle waits."""

from __future__ import annotations

import concurrent.futures
import socket
import threading
import time
from unittest.mock import MagicMock

import pytest
from tinyros import (
    TinyNetworkConfig,
    TinyNodeDescription,
    TinyServer,
    TinySubscription,
)

from flowgames.transport import FlowGamesNode, wait_for_delivery


def _free_port() -> int:
    """Reserve an ephemeral local TCP port long enough to learn its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_until(predicate: object, *, timeout_s: float = 2.0) -> bool:
    """Poll a no-argument predicate until it succeeds or the budget expires."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if callable(predicate) and predicate():
            return True
        time.sleep(0.005)
    return False


def _backpressure_network(
    publisher_port: int, stalled_port: int, healthy_port: int
) -> TinyNetworkConfig:
    """Build the three-node topology used by the backpressure test."""
    return TinyNetworkConfig(
        nodes={
            "publisher": TinyNodeDescription(
                port=publisher_port, host="127.0.0.1"
            ),
            "stalled": TinyNodeDescription(port=stalled_port, host="127.0.0.1"),
            "healthy": TinyNodeDescription(port=healthy_port, host="127.0.0.1"),
        },
        connections={
            "publisher": {
                "/value": (
                    TinySubscription(actor="stalled", cb_name="on_value"),
                    TinySubscription(actor="healthy", cb_name="on_value"),
                )
            }
        },
    )


def _publish_burst(
    publisher: FlowGamesNode,
    delivery_futures: list[concurrent.futures.Future[object]],
) -> list[float]:
    """Publish the coalescing burst and return producer-side latencies."""
    latencies: list[float] = []
    for value in range(1, 48):
        started = time.perf_counter()
        delivery_futures.extend(publisher.publish("/value", value))
        latencies.append(time.perf_counter() - started)
        time.sleep(0.005)
    return latencies


def _assert_backpressure_health(
    publisher: FlowGamesNode, transport_logger: MagicMock
) -> None:
    """Assert isolation, accounting, and prompt Goggles health reporting."""
    health = publisher.transport_health_snapshot()
    stalled = health["/value->stalled.on_value"]
    healthy = health["/value->healthy.on_value"]
    assert (
        stalled["attempted_total"] == 48
    ), "Every per-subscriber publish attempt must be counted"
    assert (
        stalled["completed_total"] == 0
    ), "A held callback must not look like confirmed delivery"
    assert (
        stalled["coalesced_total"] > 0
    ), "Stale values must be explicitly counted as coalesced"
    assert (
        stalled["in_flight_depth"] == 1
    ), "Only one RPC may be in flight to a subscriber"
    assert (
        stalled["backpressure_count_total"] >= 1
    ), "The stalled queue must record a backpressure episode"
    assert (
        stalled["backpressure_s_total"] > 0.0
    ), "Active backpressure duration must be included in health snapshots"
    assert (
        healthy["completed_total"] >= 10
    ), "The healthy subscriber must complete independently"
    assert (
        transport_logger.dictionary.call_count >= 4
    ), "Initial and first-backpressure health must reach Goggles promptly"


def test_stalled_subscriber_does_not_block_healthy_delivery_or_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A callback held past 16 sends is isolated behind a coalescing queue."""
    transport_logger = MagicMock()
    monkeypatch.setattr(
        "flowgames.transport.gg.get_logger",
        lambda *args, **kwargs: transport_logger,
    )

    publisher_port, stalled_port, healthy_port = (
        _free_port(),
        _free_port(),
        _free_port(),
    )
    release_stalled = threading.Event()
    stalled_entered = threading.Event()
    healthy_values: list[int] = []
    healthy_lock = threading.Lock()

    def stalled_callback(value: int) -> bool:
        stalled_entered.set()
        release_stalled.wait(timeout=5.0)
        return True

    def healthy_callback(value: int) -> bool:
        with healthy_lock:
            healthy_values.append(value)
        return True

    stalled_server = TinyServer(
        name=f"stalled_{stalled_port}", port=stalled_port, host="127.0.0.1"
    )
    healthy_server = TinyServer(
        name=f"healthy_{healthy_port}", port=healthy_port, host="127.0.0.1"
    )
    stalled_server.bind("on_value", stalled_callback)
    healthy_server.bind("on_value", healthy_callback)
    stalled_server.start(block=False)
    healthy_server.start(block=False)

    network = _backpressure_network(publisher_port, stalled_port, healthy_port)

    publisher: FlowGamesNode | None = None
    shutdown_elapsed = float("inf")
    delivery_futures: list[concurrent.futures.Future[object]] = []
    try:
        publisher = FlowGamesNode(name="publisher", network_config=network)
        delivery_futures.extend(publisher.publish("/value", 0))
        assert stalled_entered.wait(
            timeout=2.0
        ), "The stalled callback must receive the first value"

        publish_latencies = _publish_burst(publisher, delivery_futures)

        assert _wait_until(
            lambda: bool(healthy_values) and healthy_values[-1] == 47
        ), "The healthy subscriber must keep receiving current values"
        assert (
            max(publish_latencies) < 0.1
        ), "Producer publish latency must remain bounded by enqueue work"

        _assert_backpressure_health(publisher, transport_logger)

        shutdown_started = time.perf_counter()
        publisher.shutdown()
        shutdown_elapsed = time.perf_counter() - shutdown_started
    finally:
        if publisher is not None:
            publisher.shutdown()
        release_stalled.set()
        stalled_server.close(timeout=1.0)
        healthy_server.close(timeout=1.0)

    assert (
        shutdown_elapsed < 1.0
    ), "A stalled subscriber must not delay publisher shutdown"
    assert publisher is not None, "The publisher must have been constructed"
    assert (
        not publisher.transport_workers_alive()
    ), "Closing clients must release all transport dispatcher workers"
    assert all(
        future.done() for future in delivery_futures
    ), "Shutdown must resolve every completed, coalesced, or dropped future"


def test_delivery_wait_uses_one_deadline_for_all_futures() -> None:
    """Lifecycle cleanup cannot pay the timeout once per subscriber."""
    healthy: concurrent.futures.Future[bool] = concurrent.futures.Future()
    healthy.set_result(True)
    futures = [
        concurrent.futures.Future(),
        healthy,
        concurrent.futures.Future(),
    ]
    logger = MagicMock()

    started = time.perf_counter()
    result = wait_for_delivery(
        futures,
        timeout_s=0.05,
        logger=logger,
        context="terminated state",
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.15, "All delivery waits must share one timeout budget"
    assert (
        result.timed_out == 2
    ), "Every unfinished lifecycle delivery must be reported as timed out"
    assert (
        result.completed == 1
    ), "A healthy later subscriber must be counted after an earlier timeout"
    assert result.results == (
        True,
    ), "The healthy subscriber result must be retained after an earlier timeout"
    assert (
        logger.warning.called
    ), "Lifecycle delivery timeout must be visible through Goggles"

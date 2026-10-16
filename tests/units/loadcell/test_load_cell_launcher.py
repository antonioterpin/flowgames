"""Unit tests for the load cell launcher.

``launch_load_cell`` runs the load cell node for a whole run: it reads the
config, builds the node, starts it (a tare, or a first good reading), signals
``ready()`` and then publishes and logs ``[lift, drag]`` every period until
the run ends. Every failure, from a bus that will not open to a node gone
silent mid-run, ends in ``fatal`` with its reason and a clean stop.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

import goggles as gg
import numpy as np
import pytest
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.can import CanBusBusyError
from flowgames.environment.types import INJECTED_KEYS_KEY
from flowgames.loadcell.load_cell_launcher import (
    _publish_loop,
    launch_load_cell,
    parse_load_cell_config,
)

_LAUNCHER = "flowgames.loadcell.load_cell_launcher"

# Sentinel: the parametrized mutation deletes the key instead of setting it.
_REMOVE = object()


class _FakeClock:
    """Deterministic monotonic clock advanced by fake sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        """Return the current fake monotonic time."""
        return self.now

    def sleep(self, duration: float) -> None:
        """Advance fake time by the requested sleep duration."""
        self.now += duration


class _FakeShutdown:
    """Non-stopping GracefulShutdown context for deterministic loop tests."""

    stop = False

    def __enter__(self) -> _FakeShutdown:
        """Enter the fake shutdown context."""
        return self

    def __exit__(self, *args: object) -> None:
        """Leave the fake shutdown context."""


class _LoopNode:
    """A node for the publish loop: taring for some ticks, then not."""

    def __init__(self, clock: _FakeClock, taring_ticks: int = 0) -> None:
        self.clock = clock
        self.is_stopping = False
        self.taring_ticks = taring_ticks
        self.health_checks = 0
        self.published: list[tuple[float, str, Any]] = []

    @property
    def is_taring(self) -> bool:
        """Taring for the first ``taring_ticks`` health checks."""
        return self.health_checks <= self.taring_ticks

    def check_health(self) -> None:
        """Count the checks; stop the loop after a few."""
        self.health_checks += 1
        if self.health_checks >= 5:
            self.is_stopping = True

    def get_forces(self) -> np.ndarray:
        """The held value."""
        return np.array([1.0, 2.0])

    def publish(self, topic: str, message: Any) -> list[object]:
        """Record what was published, and when."""
        self.published.append((self.clock.now, topic, message))
        return []


@pytest.fixture
def fake_time(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    """The publish loop on a fake clock, with a non-stopping shutdown."""
    clock = _FakeClock()
    monkeypatch.setattr(f"{_LAUNCHER}.gg.GracefulShutdown", _FakeShutdown)
    monkeypatch.setattr(f"{_LAUNCHER}.time.perf_counter", clock.perf_counter)
    monkeypatch.setattr(f"{_LAUNCHER}.time.sleep", clock.sleep)
    monkeypatch.setattr(f"{_LAUNCHER}.POLLING_TIME_S", 0.001)
    return clock


@pytest.fixture
def minimal_config() -> dict[str, Any]:
    """Minimal valid config for launching the load cell node."""
    return {
        "name": "test_node",
        "experiment": "unit_test",
        "training_run_name": "load_cell_launcher",
        "first_episode_number": 0,
        "run_start_time": 0.0,
        "sampling_hz": 10.0,
    }


@pytest.fixture
def network_config(
    make_node_network_config: Callable[..., TinyNetworkConfig],
) -> TinyNetworkConfig:
    """A network where the node publishes on one data topic."""
    return make_node_network_config("test_node", ["topic"])


@pytest.fixture
def agents_config() -> AgentsConfig:
    """Basic AgentsConfig for testing."""
    return MagicMock(spec=AgentsConfig)


# --------------------------------------------------------------------- #
# The publish loop
# --------------------------------------------------------------------- #
def test_the_held_value_is_published_every_period(
    fake_time: _FakeClock,
) -> None:
    """One publish per 1/sampling_hz, of the node's latest value."""
    node = _LoopNode(fake_time)

    count = _publish_loop(
        node,
        "load_cell",
        "/forces",
        sampling_hz=10.0,
        run_start_time=0.0,
        should_publish=True,
        should_log=False,
    )

    times = [when for when, _, _ in node.published]
    assert count == 5, f"Every tick must publish, got {count}"
    assert times == pytest.approx(
        [0.1, 0.2, 0.3, 0.4, 0.5], abs=2e-3
    ), f"One publish per 100 ms period, got {times}"
    _, topic, message = node.published[0]
    assert topic == "/forces", f"Publish on the node's topic, got {topic}"
    assert message == pytest.approx([1.0, 2.0]), "Publish [lift, drag]"


def test_nothing_is_published_while_taring_but_health_is_checked(
    fake_time: _FakeClock,
) -> None:
    """During a tare the zero is moving: no value, but the checks go on."""
    node = _LoopNode(fake_time, taring_ticks=2)

    count = _publish_loop(
        node,
        "load_cell",
        "/forces",
        sampling_hz=10.0,
        run_start_time=0.0,
        should_publish=True,
        should_log=False,
    )

    assert node.health_checks == 5, "Health must be checked on every tick"
    assert count == 3, f"Only the 3 ticks after the tare publish, got {count}"


def test_the_value_is_logged_when_asked(
    fake_time: _FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With log_forces, each tick logs [lift, drag] as an episodic value."""
    logged = MagicMock()
    monkeypatch.setattr(f"{_LAUNCHER}.log_value", logged)
    node = _LoopNode(fake_time)

    _publish_loop(
        node,
        "load_cell",
        "/forces",
        sampling_hz=10.0,
        run_start_time=0.0,
        should_publish=False,
        should_log=True,
    )

    prefixes = [c.kwargs["prefix"] for c in logged.call_args_list]
    assert prefixes.count("load_cell/forces_mn") == 5, (
        f"Each tick must log the forces under load_cell/forces_mn, got"
        f" {prefixes}"
    )
    assert node.published == [], "With publishing off, nothing is published"


# --------------------------------------------------------------------- #
# The whole launch
# --------------------------------------------------------------------- #
@patch(f"{_LAUNCHER}.LoadCellPublisher")
@patch(f"{_LAUNCHER}.gg.GracefulShutdown")
def test_launch_starts_signals_ready_and_stops(
    mock_shutdown: MagicMock,
    mock_node: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """Startup, then ready(), then the loop, then a clean stop."""
    node = mock_node.return_value
    node.is_stopping = True  # end the loop at once
    node.name = "test_node"
    mock_shutdown.return_value.__enter__.return_value.stop = True

    launch_load_cell(minimal_config, agents_config, network_config)

    assert mock_node.call_args.kwargs["topic"] == "topic", (
        "The node must be handed its one data topic, got"
        f" {mock_node.call_args}"
    )
    node.startup.assert_called_once()
    node.ready.assert_called_once()
    node.fatal.assert_not_called()
    node.stop.assert_called_once()
    node.terminated.assert_called_once()


@patch(f"{_LAUNCHER}.LoadCellPublisher")
@patch(f"{_LAUNCHER}.gg.GracefulShutdown")
def test_a_node_that_only_logs_gets_no_topic(
    mock_shutdown: MagicMock,
    mock_node: MagicMock,
    minimal_config: dict[str, Any],
    make_node_network_config: Callable[..., TinyNetworkConfig],
    agents_config: AgentsConfig,
) -> None:
    """With publish_forces off, no data topic is needed or used."""
    node = mock_node.return_value
    node.is_stopping = True
    node.name = "test_node"
    mock_shutdown.return_value.__enter__.return_value.stop = True
    minimal_config["publish_forces"] = False

    launch_load_cell(
        minimal_config, agents_config, make_node_network_config("test_node")
    )

    assert (
        mock_node.call_args.kwargs["topic"] is None
    ), f"A node that only logs has no topic, got {mock_node.call_args}"
    node.ready.assert_called_once()


@patch(f"{_LAUNCHER}.LoadCellPublisher")
def test_a_failing_startup_signals_fatal_and_stops(
    mock_node: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """A refused startup tare ends the run, saying why, never ready()."""
    node = mock_node.return_value
    node.name = "test_node"
    node.is_stopping = False
    node.startup.side_effect = RuntimeError("refused the tare (Nack)")

    launch_load_cell(minimal_config, agents_config, network_config)

    node.ready.assert_not_called()
    assert "refused the tare (Nack)" in str(
        node.fatal.call_args
    ), f"fatal must carry the reason, got {node.fatal.call_args}"
    node.stop.assert_called_once()
    node.terminated.assert_called_once()


@patch(f"{_LAUNCHER}.LoadCellPublisher")
def test_a_failing_health_check_signals_fatal_and_stops(
    mock_node: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
    fake_time: _FakeClock,
) -> None:
    """A driver fault mid-run ends the run with the driver's message."""
    node = mock_node.return_value
    node.name = "test_node"
    node.is_stopping = False
    node.is_taring = False
    node.check_health.side_effect = RuntimeError(
        "Load cell fault: Another sender sent _T_ to load cell node 108"
    )

    launch_load_cell(minimal_config, agents_config, network_config)

    node.ready.assert_called_once()
    assert "Another sender sent _T_" in str(
        node.fatal.call_args
    ), f"fatal must carry the driver's message, got {node.fatal.call_args}"
    node.stop.assert_called_once()
    node.terminated.assert_called_once()


@patch(f"{_LAUNCHER}.LoadCellPublisher")
def test_a_load_cell_that_will_not_open_ends_the_launch_cleanly(
    mock_node: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """The node signals fatal itself; the launcher returns without raising.

    An operator tool left open is the likeliest cause, and the run should
    end at once, saying so, rather than wait for a startup timeout.
    """
    mock_node.side_effect = CanBusBusyError(
        "An operator tool is using CAN channel 0."
    )

    launch_load_cell(minimal_config, agents_config, network_config)


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        pytest.param(
            "sampling_hz", _REMOVE, "sampling_hz must be > 0", id="missing"
        ),
        pytest.param("sampling_hz", 0.0, "sampling_hz must be > 0", id="zero"),
        pytest.param(
            "publish_forces",
            False,
            "publish_forces and log_forces are both off",
            id="both-off",
        ),
    ],
)
def test_invalid_rate_or_output_config_raises(
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
    key: str,
    value: Any,
    match: str,
) -> None:
    """A missing or non-positive rate, or a node with no output, is refused."""
    if value is _REMOVE:
        del minimal_config[key]
    else:
        minimal_config[key] = value
    if key == "publish_forces":
        minimal_config["log_forces"] = False
    with pytest.raises(ValueError, match=match):
        launch_load_cell(minimal_config, agents_config, network_config)


@pytest.mark.parametrize(
    ("topics", "match"),
    [
        pytest.param(None, "must publish, but no publisher", id="none"),
        pytest.param(
            ["topic1", "topic2"], "must publish on exactly one", id="multiple"
        ),
    ],
)
def test_wrong_publisher_count_raises(
    minimal_config: dict[str, Any],
    agents_config: AgentsConfig,
    make_node_network_config: Callable[..., TinyNetworkConfig],
    topics: list[str] | None,
    match: str,
) -> None:
    """The node publishes on exactly one data topic."""
    net_config = make_node_network_config("test_node", topics)
    with pytest.raises(ValueError, match=match):
        launch_load_cell(minimal_config, agents_config, net_config)


# --------------------------------------------------------------------- #
# Config parsing
# --------------------------------------------------------------------- #
def test_a_typod_key_is_named_not_silently_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``tare_at_start`` would leave the startup tare on, unnoticed."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)

    config = parse_load_cell_config(
        {"name": "load_cell", "node": 108, "tare_at_start": False}
    )

    assert config.node == 108, "The known keys must still be read"
    assert log.warning.called, "A dropped unknown key must be warned about"
    assert "tare_at_start" in log.warning.call_args[0][0], (
        "The warning must name the dropped key, got"
        f" {log.warning.call_args[0][0]}"
    )


def test_launcher_and_injected_keys_are_not_flagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launcher's own keys and the env's injected ones are expected."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)

    parse_load_cell_config(
        {
            "name": "load_cell",
            "publish_forces": True,
            "log_forces": False,
            "sampling_hz": 30.0,
            "run_start_time": 123.0,
            "env_node_name": "env",
            "command_topic": "/load_cell/cmd",
            INJECTED_KEYS_KEY: ["env_node_name", "command_topic", "name"],
        }
    )

    assert (
        not log.warning.called
    ), f"Expected keys must be silent, got {log.warning.call_args_list}"

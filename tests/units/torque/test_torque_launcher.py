"""Unit tests for the torque launcher logic."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

import goggles as gg
import pytest
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import INJECTED_KEYS_KEY
from flowgames.torque.torque_sensor_launcher import (
    _publish_loop,
    _resolve_rates,
    _resolve_torque_port,
    launch_torque_sensor,
    parse_torque_config,
)

# Sentinel: the parametrized mutation deletes the key instead of setting it.
_REMOVE = object()


class _FakeClock:
    """Deterministic monotonic clock advanced by fake sleeps and stalls."""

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


class _StallingTorquePublisher:
    """Inject one stall and record the next three torque publications."""

    is_stopping = False

    def __init__(self, clock: _FakeClock) -> None:
        self.clock = clock
        self.stalled = False
        self.publish_times: list[float] = []

    def get_torque(self) -> float:
        """Return torque after injecting a single 450 ms acquisition stall."""
        if not self.stalled:
            self.stalled = True
            self.clock.now += 0.45
        return 1.0

    def publish(self, topic: str, message: Any) -> list[object]:
        """Record publication time and stop after three samples."""
        del topic, message
        self.publish_times.append(self.clock.now)
        if len(self.publish_times) == 3:
            self.is_stopping = True
        return []


def test_publish_loop_drops_deadline_debt_after_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torque sampling never replays missed slots as a catch-up cluster."""
    clock = _FakeClock()
    publisher = _StallingTorquePublisher(clock)
    monkeypatch.setattr(
        "flowgames.torque.torque_sensor_launcher.gg.GracefulShutdown",
        _FakeShutdown,
    )
    monkeypatch.setattr(
        "flowgames.torque.torque_sensor_launcher.time.perf_counter",
        clock.perf_counter,
    )
    monkeypatch.setattr(
        "flowgames.torque.torque_sensor_launcher.time.sleep",
        clock.sleep,
    )
    monkeypatch.setattr(
        "flowgames.torque.torque_sensor_launcher.POLLING_TIME_S",
        0.001,
    )

    _publish_loop(
        publisher,
        "torque",
        "/torque",
        sampling_hz=10.0,
        run_start_time=0.0,
        should_publish=True,
        should_log=False,
    )

    assert publisher.publish_times == pytest.approx([0.55, 0.65, 0.75]), (
        "A 450 ms stall should yield one late sample, followed by 100 ms "
        f"spacing; got {publisher.publish_times}."
    )


@pytest.fixture
def minimal_config() -> dict[str, Any]:
    """Minimal valid config for launching a TorquePublisher."""
    return {
        "name": "test_node",
        "experiment": "unit_test",
        "training_run_name": "torque_launcher",
        "first_episode_number": 0,
        "run_start_time": 0.0,
        "sampling_hz": 10.0,
        "measure_hz": 20.0,
        "sim_config": {},
        "timeout": 0.1,
        "filter_configs": [],
    }


@pytest.fixture
def network_config(
    make_node_network_config: Callable[..., TinyNetworkConfig],
) -> TinyNetworkConfig:
    """Basic TinyNetworkConfig for testing, with dynamic free port."""
    return make_node_network_config("test_node", ["topic"])


@pytest.fixture
def agents_config() -> AgentsConfig:
    """Basic AgentsConfig for testing."""
    return MagicMock(spec=AgentsConfig)


@patch("flowgames.torque.torque_sensor_launcher.TorquePublisher")
@patch("flowgames.torque.torque_sensor_launcher.gg.GracefulShutdown")
def test_launch_torque_sensor_runs_and_stops(
    mock_shutdown: MagicMock,
    mock_publisher: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """launch_torque_sensor starts the publisher and shuts down cleanly."""
    instance = mock_publisher.return_value
    instance.is_stopping = True  # exit loop immediately
    instance.name = "test_node"

    mock_shutdown.return_value.__enter__.return_value.stop = True
    mock_shutdown.return_value.__exit__.return_value = False

    launch_torque_sensor(minimal_config, agents_config, network_config)

    instance.startup.assert_called_once_with(20.0)
    instance.wait_for_first_measurement.assert_called_once()
    instance.ready.assert_called_once()
    instance.terminated.assert_called_once()


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        pytest.param(
            "sampling_hz",
            _REMOVE,
            "sampling_hz must be > 0",
            id="missing-sampling_hz",
        ),
        pytest.param(
            "sampling_hz",
            0.0,
            "sampling_hz must be > 0",
            id="zero-sampling_hz",
        ),
        pytest.param(
            "measure_hz", 0.0, "measure_hz must be > 0", id="zero-measure_hz"
        ),
        pytest.param(
            "first_measurement_timeout_s",
            0.0,
            "first_measurement_timeout_s must be > 0",
            id="zero-first_measurement_timeout_s",
        ),
    ],
)
def test_invalid_rate_or_timeout_config_raises(
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
    key: str,
    value: Any,
    match: str,
) -> None:
    """Missing or non-positive rate/timeout config values are rejected."""
    if value is _REMOVE:
        del minimal_config[key]
    else:
        minimal_config[key] = value
    with pytest.raises(ValueError, match=match):
        launch_torque_sensor(minimal_config, agents_config, network_config)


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
    """A publisher count other than exactly one is rejected."""
    net_config = make_node_network_config("test_node", topics)
    with pytest.raises(ValueError, match=match):
        launch_torque_sensor(minimal_config, agents_config, net_config)


@pytest.mark.parametrize("bad_measure_hz", [0.5, 1.9, 49.5])
def test_measure_hz_non_integer_raises(bad_measure_hz: float) -> None:
    """Non-integer-valued measure_hz is rejected before it truncates.

    ``startup`` passes ``int(measure_hz)`` to ``set_datarate``; a fractional
    rate would either truncate to 0 (crashing the sensor) or silently sample
    at the truncated integer. Both are rejected with a clear ValueError.
    """
    config = {"sampling_hz": 10.0, "measure_hz": bad_measure_hz}
    with pytest.raises(
        ValueError, match="measure_hz must be a positive integer"
    ):
        _resolve_rates(config, should_publish=True, should_log=True)


@pytest.mark.parametrize("good_measure_hz", [1, 50, 50.0, 1000])
def test_measure_hz_integer_valued_accepted(
    good_measure_hz: float,
) -> None:
    """Integer-valued measure_hz (int or float like 50.0) is accepted."""
    config = {"sampling_hz": 10.0, "measure_hz": good_measure_hz}
    sampling_hz, measure_hz = _resolve_rates(
        config, should_publish=True, should_log=True
    )
    assert (
        sampling_hz == 10.0
    ), f"sampling_hz must pass through unchanged, got {sampling_hz}"
    assert measure_hz == float(good_measure_hz), (
        "An integer-valued measure_hz must be accepted as float, got"
        f" {measure_hz}"
    )


@patch("flowgames.torque.torque_sensor_launcher.TorquePublisher")
def test_launch_torque_sensor_first_measurement_timeout(
    mock_publisher: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """A first measurement that never arrives triggers fatal + teardown.

    The launcher must wait with a bounded timeout (pinned by the
    ``wait_for_first_measurement(timeout=...)`` call below; the publisher
    is mocked, so wall-clock timing is not observable here), signal
    ``fatal`` on expiry, never publish ``ready``, and still tear the node
    down cleanly (stop the read thread + ``terminated``) instead of
    hanging forever.
    """
    minimal_config["first_measurement_timeout_s"] = 0.05
    instance = mock_publisher.return_value
    instance.name = "test_node"
    instance.is_stopping = False
    instance.wait_for_first_measurement.return_value = False

    launch_torque_sensor(minimal_config, agents_config, network_config)

    instance.startup.assert_called_once_with(20.0)
    instance.wait_for_first_measurement.assert_called_once_with(timeout=0.05)
    instance.fatal.assert_called_once()
    instance.ready.assert_not_called()
    instance.stop.assert_called_once()
    instance.terminated.assert_called_once()


# --- Port resolution (no hardware; the USB layer is mocked) ------------------


@patch("flowgames.torque.torque_sensor_launcher.RUN_ON_HARDWARE", True)
@patch("flowgames.torque.gsv3.hw.TorqueSensorGSV.detect_port")
def test_resolve_torque_port_noop_without_detect_flag(
    mock_detect: MagicMock,
) -> None:
    """Without detect_port the hard-coded port is left untouched."""
    config = {"port": "/dev/ttyUSB7"}
    _resolve_torque_port(config)
    mock_detect.assert_not_called()
    assert config == {
        "port": "/dev/ttyUSB7"
    }, f"Without detect_port the config must be untouched, got {config}"


@patch("flowgames.torque.torque_sensor_launcher.RUN_ON_HARDWARE", False)
@patch("flowgames.torque.gsv3.hw.TorqueSensorGSV.detect_port")
def test_resolve_torque_port_sim_pops_flag_without_detecting(
    mock_detect: MagicMock,
) -> None:
    """In sim the flag is consumed but no detection runs and port stays."""
    config = {"detect_port": True, "port": "/dev/ttyUSB0"}
    _resolve_torque_port(config)
    mock_detect.assert_not_called()
    assert (
        "detect_port" not in config
    ), f"The detect_port flag must be consumed, got {config}"
    assert (
        config["port"] == "/dev/ttyUSB0"
    ), f"In sim no detection runs, so the port stays, got {config['port']}"


@patch("flowgames.torque.torque_sensor_launcher.RUN_ON_HARDWARE", True)
@patch(
    "flowgames.torque.gsv3.hw.TorqueSensorGSV.detect_port",
    return_value=["/dev/ttyUSB3", "/dev/ttyUSB5"],
)
def test_resolve_torque_port_detects_on_hardware(
    mock_detect: MagicMock,
) -> None:
    """On hardware the detected data port overrides the hard-coded fallback."""
    config = {"detect_port": True, "port": "/dev/ttyUSB0"}
    _resolve_torque_port(config)
    mock_detect.assert_called_once_with()
    assert (
        config["port"] == "/dev/ttyUSB3"
    ), f"The detected port must override the fallback, got {config['port']}"
    assert (
        "detect_port" not in config
    ), f"The detect_port flag must be consumed, got {config}"


@patch("flowgames.torque.torque_sensor_launcher.RUN_ON_HARDWARE", True)
@patch("flowgames.torque.gsv3.hw.TorqueSensorGSV.detect_port", return_value=[])
def test_resolve_torque_port_raises_when_nothing_detected(
    mock_detect: MagicMock,
) -> None:
    """Requesting detection with no amplifier present fails loudly."""
    config = {"detect_port": True, "port": "/dev/ttyUSB0"}
    with pytest.raises(RuntimeError, match="no GSV torque amplifier"):
        _resolve_torque_port(config)
    mock_detect.assert_called_once_with()


@patch("flowgames.torque.torque_sensor_launcher.RUN_ON_HARDWARE", True)
@patch(
    "flowgames.torque.gsv3.hw.TorqueSensorGSV.detect_port",
    return_value=["/dev/ttyUSB3"],
)
@patch("flowgames.torque.torque_sensor_launcher.TorquePublisher")
@patch("flowgames.torque.torque_sensor_launcher.gg.GracefulShutdown")
def test_launch_torque_sensor_resolves_port_before_config(
    mock_shutdown: MagicMock,
    mock_publisher: MagicMock,
    mock_detect: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """launch_torque_sensor detects the port and drops the detect_port key.

    ``TorqueSensorConfig.from_config`` must never see ``detect_port``, and the
    sensor must be built with the detected device rather than the fallback.
    """
    instance = mock_publisher.return_value
    instance.is_stopping = True
    instance.name = "test_node"
    mock_shutdown.return_value.__enter__.return_value.stop = True
    mock_shutdown.return_value.__exit__.return_value = False

    minimal_config["detect_port"] = True
    minimal_config["port"] = "/dev/ttyUSB0"

    launch_torque_sensor(minimal_config, agents_config, network_config)

    mock_detect.assert_called_once_with()
    assert (
        "detect_port" not in minimal_config
    ), f"The launcher must consume the detect_port flag, got {minimal_config}"
    torque_config = mock_publisher.call_args.kwargs["torque_sensor_config"]
    assert torque_config.port == "/dev/ttyUSB3", (
        "The sensor config must carry the detected port, got"
        f" {torque_config.port}"
    )


def test_parse_torque_config_warns_on_unknown_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo'd key in the torque config is named, not silently lost.

    ``PrettyConfig.from_config`` drops unknown keys, so e.g. ``baudrate``
    would leave the default baud rate in force on the bench.
    """
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    cfg = parse_torque_config(
        {
            "name": "torque",
            "port": "/dev/ttyUSB7",
            "baudrate": 38400,  # deliberate typo (baud_rate)
        }
    )
    assert cfg.port == "/dev/ttyUSB7", "The known keys must still be read."
    assert (
        log.warning.called
    ), "A dropped unknown key must be warned about, not silently lost."
    assert "baudrate" in log.warning.call_args[0][0], (
        "The warning must name the dropped key, got"
        f" {log.warning.call_args[0][0]}"
    )


def test_parse_torque_config_accepts_launcher_and_injected_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Launcher-level keys and declared injected keys are not flagged."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    parse_torque_config(
        {
            "name": "torque",
            "publish_torque": True,
            "log_torque": False,
            "sampling_hz": 10.0,
            "measure_hz": 50.0,
            "first_measurement_timeout_s": 5.0,
            "run_start_time": 123.0,
            "env_node_name": "env",
            "command_topic": "/torque/cmd",
            INJECTED_KEYS_KEY: ["env_node_name", "command_topic", "name"],
        }
    )
    assert (
        not log.warning.called
    ), f"Expected keys must be silent, got {log.warning.call_args_list}"

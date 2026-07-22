"""Unit tests for the torque launcher logic."""

import time
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.torque.torque_sensor_launcher import (
    _resolve_rates,
    launch_torque_sensor,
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
def network_config(pick_free_port) -> TinyNetworkConfig:
    """Basic TinyNetworkConfig for testing, with dynamic free port."""
    port = pick_free_port()
    return TinyNetworkConfig(
        nodes={"test_node": MagicMock(port=port, host="localhost")},
        connections={"test_node": {"topic": []}},
    )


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


def test_missing_sampling_hz_raises(
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """Missing sampling_hz should raise ValueError."""
    del minimal_config["sampling_hz"]
    with pytest.raises(ValueError, match="sampling_hz must be > 0"):
        launch_torque_sensor(minimal_config, agents_config, network_config)


def test_sampling_hz_zero_raises(
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """sampling_hz of 0 should raise ValueError."""
    minimal_config["sampling_hz"] = 0.0
    with pytest.raises(ValueError, match="sampling_hz must be > 0"):
        launch_torque_sensor(minimal_config, agents_config, network_config)


def test_measure_hz_zero_raises(
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """measure_hz of 0 should raise ValueError."""
    minimal_config["measure_hz"] = 0.0
    with pytest.raises(ValueError, match="measure_hz must be > 0"):
        launch_torque_sensor(minimal_config, agents_config, network_config)


def test_missing_publishers_raises(
    minimal_config: dict[str, Any],
    agents_config: AgentsConfig,
    pick_free_port: Any,
) -> None:
    """No publishers in network config should raise ValueError."""
    port = pick_free_port()
    net_config = TinyNetworkConfig(
        nodes={"test_node": MagicMock(port=port, host="localhost")},
        connections={},
    )
    with pytest.raises(ValueError, match="must publish, but no publisher"):
        launch_torque_sensor(minimal_config, agents_config, net_config)


def test_multiple_publishers_raises(
    minimal_config: dict[str, Any],
    agents_config: AgentsConfig,
    pick_free_port: Any,
) -> None:
    """Multiple publishers in network config should raise ValueError."""
    port = pick_free_port()
    net_config = TinyNetworkConfig(
        nodes={"test_node": MagicMock(port=port, host="localhost")},
        connections={"test_node": {"topic1": [], "topic2": []}},
    )
    with pytest.raises(ValueError, match="must publish on exactly one"):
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
    assert sampling_hz == 10.0
    assert measure_hz == float(good_measure_hz)
    assert float(measure_hz).is_integer()


@patch("flowgames.torque.torque_sensor_launcher.TorquePublisher")
def test_launch_torque_sensor_first_measurement_timeout(
    mock_publisher: MagicMock,
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """A first measurement that never arrives triggers fatal + teardown.

    The launcher must wait with a bounded timeout, signal ``fatal`` on
    expiry, never publish ``ready``, and still tear the node down cleanly
    (stop the read thread + ``terminated``) instead of hanging forever.
    """
    minimal_config["first_measurement_timeout_s"] = 0.05
    instance = mock_publisher.return_value
    instance.name = "test_node"
    instance.is_stopping = False
    instance.wait_for_first_measurement.return_value = False

    start = time.perf_counter()
    launch_torque_sensor(minimal_config, agents_config, network_config)
    elapsed = time.perf_counter() - start

    instance.startup.assert_called_once_with(20.0)
    instance.wait_for_first_measurement.assert_called_once_with(timeout=0.05)
    instance.fatal.assert_called_once()
    instance.ready.assert_not_called()
    instance.stop.assert_called_once()
    instance.terminated.assert_called_once()
    # The bounded wait must not hang the node.
    assert elapsed < 5.0


def test_first_measurement_timeout_non_positive_raises(
    minimal_config: dict[str, Any],
    network_config: TinyNetworkConfig,
    agents_config: AgentsConfig,
) -> None:
    """A non-positive first_measurement_timeout_s is rejected."""
    minimal_config["first_measurement_timeout_s"] = 0.0
    with pytest.raises(
        ValueError, match="first_measurement_timeout_s must be > 0"
    ):
        launch_torque_sensor(minimal_config, agents_config, network_config)

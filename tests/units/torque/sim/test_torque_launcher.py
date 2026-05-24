"""Unit tests for the torque launcher logic."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor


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

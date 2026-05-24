"""Tests for TorquePublisher behavior (isolated from TinyROS runtime).

Verifies that read_once returns measurements or None, filters transform
output, sim sensors register callbacks, hw sensors do not, and on_stop
delegates to the sensor.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from tinyros import TinyNetworkConfig

from flowgames.component import Component
from flowgames.torque.publisher import TorquePublisher
from flowgames.torque.sim.sinusoid import TorqueSensorSim
from flowgames.torque.torque_sensor import TorqueSensorConfig


@pytest.fixture
def torque_config() -> TorqueSensorConfig:
    """Basic TorqueSensorConfig for testing."""
    return TorqueSensorConfig.from_config(
        {
            "name": "test_node",
            "sim_config": {},
            "timeout": 1.0,
            "filter_configs": [],
        }
    )


@pytest.fixture
def flipped_torque_config() -> TorqueSensorConfig:
    """TorqueSensorConfig with a scalar filter to flip the sign."""
    return TorqueSensorConfig.from_config(
        {
            "name": "test_node",
            "sim_config": {},
            "timeout": 1.0,
            "filter_configs": [
                {"type": "ScaleFilter", "parameters": {"scale": -1.0}},
            ],
        }
    )


@pytest.fixture
def network_config() -> TinyNetworkConfig:
    """Minimal TinyNetworkConfig."""
    return TinyNetworkConfig(nodes={}, connections={})


@pytest.fixture
def publisher(
    torque_config: TorqueSensorConfig,
    network_config: TinyNetworkConfig,
) -> TorquePublisher:
    """TorquePublisher instance with mocked sensor."""
    with (
        patch(
            "flowgames.torque.publisher.ComponentNode.__init__",
            return_value=None,
        ),
        patch(
            "flowgames.torque.publisher.get_torque_sensor",
            return_value=MagicMock(),
        ),
    ):
        pub = TorquePublisher(torque_config, network_config)
    return pub


@pytest.fixture
def flipped_publisher(
    flipped_torque_config: TorqueSensorConfig,
    network_config: TinyNetworkConfig,
) -> TorquePublisher:
    """TorquePublisher with sign-flipping filter."""
    with (
        patch(
            "flowgames.torque.publisher.ComponentNode.__init__",
            return_value=None,
        ),
        patch(
            "flowgames.torque.publisher.get_torque_sensor",
            return_value=MagicMock(),
        ),
    ):
        pub = TorquePublisher(flipped_torque_config, network_config)
    return pub


def test_read_once_returns_value(publisher: TorquePublisher) -> None:
    """read_once() returns the measurement from the sensor."""
    publisher.torque_sensor = MagicMock()
    publisher.torque_sensor.read_measurement.return_value = 0.42

    result = publisher.read_once()
    assert result == 0.42


def test_read_once_returns_none(publisher: TorquePublisher) -> None:
    """read_once() returns None if the sensor returns None."""
    publisher.torque_sensor = MagicMock()
    publisher.torque_sensor.read_measurement.return_value = None

    result = publisher.read_once()
    assert result is None


def test_read_once_flipped(flipped_publisher: TorquePublisher) -> None:
    """Scalar filter negates the measurement."""
    flipped_publisher.torque_sensor = MagicMock()
    flipped_publisher.torque_sensor.read_measurement.return_value = 0.25

    result = flipped_publisher.read_once()
    result = flipped_publisher.filter(np.array([result])).item()

    assert result == -0.25


def test_sim_sensor_registers_callback() -> None:
    """TorquePublisher registers on_torque_measurement for sim sensors."""
    torque_config = TorqueSensorConfig.from_config(
        {
            "name": "test_node",
            "sim_config": {},
            "timeout": 1.0,
            "filter_configs": [],
        }
    )
    network_config = TinyNetworkConfig(nodes={}, connections={})
    sim_sensor = TorqueSensorSim(torque_config)

    with (
        patch(
            "flowgames.torque.publisher.ComponentNode.__init__",
            return_value=None,
        ),
        patch(
            "flowgames.torque.publisher.get_torque_sensor",
            return_value=sim_sensor,
        ),
    ):
        pub = TorquePublisher(torque_config, network_config)

    assert hasattr(pub, "on_torque_measurement")
    pub.on_torque_measurement(1.23)  # type: ignore[attr-defined]
    assert sim_sensor.avg_torque == 1.23


def test_hw_sensor_does_not_register_callback() -> None:
    """TorquePublisher does NOT add on_torque_measurement for hw sensors."""

    class FakeHWSensor(Component):
        hw = True

    torque_config = TorqueSensorConfig.from_config(
        {
            "name": "test_node",
            "sim_config": {},
            "timeout": 1.0,
            "filter_configs": [],
        }
    )
    network_config = TinyNetworkConfig(nodes={}, connections={})
    hw_sensor = FakeHWSensor()

    with (
        patch(
            "flowgames.torque.publisher.ComponentNode.__init__",
            return_value=None,
        ),
        patch(
            "flowgames.torque.publisher.get_torque_sensor",
            return_value=hw_sensor,
        ),
    ):
        pub = TorquePublisher(torque_config, network_config)

    assert not hasattr(pub, "on_torque_measurement")
    with pytest.raises(AttributeError):
        pub.on_torque_measurement(1.0)  # type: ignore[attr-defined]


def test_stop_calls_sensor_stop(publisher: TorquePublisher) -> None:
    """stop() calls the sensor's stop() and marks the publisher stopping."""
    mock_sensor = MagicMock()
    publisher.torque_sensor = mock_sensor
    publisher.is_stopping = False
    publisher.name = "test_node"
    publisher._running = False
    publisher._worker = None

    publisher.stop()
    mock_sensor.stop.assert_called_once()
    assert (
        publisher.is_stopping is True
    ), "is_stopping should be set after stop()."

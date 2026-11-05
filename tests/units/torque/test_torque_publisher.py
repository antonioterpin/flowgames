"""Tests for TorquePublisher behavior (isolated from TinyROS runtime).

Verifies that read_once returns None and warns when the sensor read
raises, sim sensors register callbacks, hw sensors do not, and stop
delegates to the sensor.
"""

from collections.abc import Callable
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from tinyros import TinyNetworkConfig

from flowgames.component import Component
from flowgames.environment.types import FlowGamesCmd
from flowgames.torque.gsv3.sim.sensor import TorqueSensorSim
from flowgames.torque.publisher import TorquePublisher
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
def make_publisher(
    torque_config: TorqueSensorConfig,
    empty_network_config: TinyNetworkConfig,
) -> Callable[..., TorquePublisher]:
    """Factory building publishers around a given sensor, node init bypassed."""

    def _make(sensor: object) -> TorquePublisher:
        with (
            patch(
                "flowgames.torque.publisher.ComponentNode.__init__",
                return_value=None,
            ),
            patch(
                "flowgames.torque.publisher.get_torque_sensor",
                return_value=sensor,
            ),
        ):
            return TorquePublisher(torque_config, empty_network_config)

    return _make


@pytest.fixture
def publisher(
    make_publisher: Callable[..., TorquePublisher],
) -> TorquePublisher:
    """TorquePublisher instance with mocked sensor."""
    return make_publisher(MagicMock())


def test_read_once_exception_returns_none_and_warns(
    publisher: TorquePublisher,
) -> None:
    """read_once() returns None and warns when the sensor read raises."""
    publisher.torque_sensor = MagicMock()
    publisher.torque_sensor.read_measurement.side_effect = Exception("boom")
    publisher._episodic_logger = MagicMock()

    result = publisher.read_once()

    assert result is None, "read_once should swallow the error and return None"
    publisher._episodic_logger.warning.assert_called_once()
    warned = publisher._episodic_logger.warning.call_args.args[0]
    assert "boom" in warned, "the warning should carry the sensor error"


def test_sim_sensor_registers_callback(
    torque_config: TorqueSensorConfig,
    make_publisher: Callable[..., TorquePublisher],
) -> None:
    """TorquePublisher registers on_torque_measurement for sim sensors."""
    sim_sensor = TorqueSensorSim(torque_config)

    pub = make_publisher(sim_sensor)

    assert hasattr(
        pub, "on_torque_measurement"
    ), "A sim sensor must get the on_torque_measurement callback."
    pub.on_torque_measurement(1.23)  # type: ignore[attr-defined]
    assert (
        sim_sensor.avg_torque == 1.23
    ), f"The callback must reach the sensor, got {sim_sensor.avg_torque}"


def test_hw_sensor_does_not_register_callback(
    make_publisher: Callable[..., TorquePublisher],
) -> None:
    """TorquePublisher does NOT add on_torque_measurement for hw sensors."""

    class FakeHWSensor(Component):
        hw = True

    pub = make_publisher(FakeHWSensor())

    assert not hasattr(
        pub, "on_torque_measurement"
    ), "A hw sensor reads its own torque; no callback must be added."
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


def test_reset_simulation_resets_and_primes_latest_measurement(
    publisher: TorquePublisher,
) -> None:
    """The reset command primes the pipeline with a fresh filtered value."""
    sensor = MagicMock(hw=False)
    publisher.torque_sensor = sensor
    publisher.name = "test_node"
    publisher.filter = MagicMock()
    publisher.filter.return_value = np.array([-0.75])
    publisher.read_once = MagicMock(return_value=1.25)
    publisher.ready = MagicMock()
    publisher.latest_torque = 2.0
    publisher._first_measurement_event.set()

    publisher.on_cmd(
        FlowGamesCmd(command="reset_simulation", data={}).to_dict()
    )

    sensor.reset_episode.assert_called_once_with()
    publisher.filter.reset.assert_called_once_with()
    publisher.read_once.assert_called_once_with()
    publisher.filter.assert_called_once_with(np.array([1.25]))
    assert (
        publisher.latest_torque == -0.75
    ), "The latest torque should be replaced by the fresh filtered value."
    assert (
        publisher.latest_torque != 2.0
    ), "The previous episode's torque must not be retained."
    assert (
        publisher._first_measurement_event.is_set()
    ), "The primed measurement should mark acquisition ready."
    publisher.ready.assert_called_once_with()


def test_reset_simulation_retries_until_measurement(
    publisher: TorquePublisher,
) -> None:
    """The reset command retries until it can prime a fresh measurement."""
    publisher.torque_sensor = MagicMock(hw=False)
    publisher.name = "test_node"
    publisher.filter = MagicMock(return_value=np.array([-0.5]))
    publisher.read_once = MagicMock(side_effect=[None, 1.5])
    publisher.ready = MagicMock()
    publisher.latest_torque = 2.0

    publisher.on_cmd(
        FlowGamesCmd(command="reset_simulation", data={}).to_dict()
    )

    assert (
        publisher.read_once.call_count == 2
    ), "The reset should retry after an invalid measurement."
    publisher.filter.assert_called_once_with(np.array([1.5]))
    assert (
        publisher.latest_torque == -0.5
    ), "The retry's filtered measurement should replace the old value."
    publisher.ready.assert_called_once_with()


def test_reset_simulation_retry_times_out(
    publisher: TorquePublisher,
) -> None:
    """The reset command times out when no valid measurement arrives."""
    publisher.torque_sensor = MagicMock(hw=False)
    publisher.name = "test_node"
    publisher.filter = MagicMock()
    publisher.read_once = MagicMock(return_value=None)
    publisher.ready = MagicMock()

    with (
        patch(
            "flowgames.torque.publisher.time.perf_counter",
            side_effect=[0.0, publisher.config.timeout + 0.1],
        ),
        pytest.raises(TimeoutError, match="No valid torque measurement"),
    ):
        publisher.on_cmd(
            FlowGamesCmd(command="reset_simulation", data={}).to_dict()
        )

    publisher.ready.assert_not_called()


def test_hardware_rejects_simulation_reset(publisher: TorquePublisher) -> None:
    """The simulation command cannot alter hardware acquisition state."""
    sensor = MagicMock(hw=True)
    publisher.torque_sensor = sensor
    publisher.name = "test_node"
    publisher.filter = MagicMock()
    publisher.latest_torque = 2.0

    with pytest.raises(ValueError, match="only valid for simulated"):
        publisher.on_cmd(
            FlowGamesCmd(command="reset_simulation", data={}).to_dict()
        )

    sensor.reset_episode.assert_not_called()
    publisher.filter.reset.assert_not_called()
    assert (
        publisher.latest_torque == 2.0
    ), "Hardware latest torque must retain its existing lifecycle."

"""Tests for the TorquePublisher measurement read loop.

Verifies the read -> filter -> store composition of ``_read_loop``: a
successful sensor read lands (filtered) in ``get_torque`` and sets the
first-measurement event, while a raising sensor warns and stores
nothing. The loop is driven deterministically by having the sensor
side effect clear ``_running`` after one iteration (no sleeps).
"""

from collections.abc import Callable
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
from tinyros import TinyNetworkConfig

from flowgames.torque.publisher import TorquePublisher
from flowgames.torque.torque_sensor import TorqueSensorConfig


@pytest.fixture
def make_publisher(
    empty_network_config: TinyNetworkConfig,
) -> Callable[[list[dict]], TorquePublisher]:
    """Factory: TorquePublisher isolated from TinyROS with a mocked sensor."""

    def _make(filter_configs: list[dict]) -> TorquePublisher:
        torque_config = TorqueSensorConfig.from_config(
            {
                "name": "test_node",
                "sim_config": {},
                "timeout": 1.0,
                "filter_configs": filter_configs,
            }
        )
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
            pub = TorquePublisher(torque_config, empty_network_config)
        pub.name = "test_node"
        return pub

    return _make


def _run_loop_once(pub: TorquePublisher, read_result: object) -> None:
    """Run _read_loop for exactly one iteration, deterministically.

    The mocked sensor read clears ``_running`` before returning (or
    raising), so the while loop exits after the first pass.
    """

    def read_and_stop() -> object:
        pub._running = False
        if isinstance(read_result, BaseException):
            raise read_result
        return read_result

    sensor_mock = cast(MagicMock, pub.torque_sensor)
    sensor_mock.read_measurement.side_effect = read_and_stop
    pub._running = True
    pub._read_loop()


def test_read_loop_stores_filtered_measurement(
    make_publisher: Callable[[list[dict]], TorquePublisher],
) -> None:
    """A sensor reading lands in get_torque after passing the filter."""
    pub = make_publisher(
        [{"type": "ScaleFilter", "parameters": {"scale": -1.0}}]
    )

    _run_loop_once(pub, 0.5)

    assert pub.get_torque() == -0.5, (
        "get_torque should return the filtered (sign-flipped) reading "
        f"-0.5, got {pub.get_torque()}."
    )


def test_read_loop_sets_first_measurement_event(
    make_publisher: Callable[[list[dict]], TorquePublisher],
) -> None:
    """The first stored measurement sets the first-measurement event."""
    pub = make_publisher([])
    assert (
        not pub._first_measurement_event.is_set()
    ), "Event must start unset before any measurement arrives."

    _run_loop_once(pub, 0.25)

    assert (
        pub._first_measurement_event.is_set()
    ), "The first successful read must set the first-measurement event."
    assert (
        pub.wait_for_first_measurement(timeout=0) is True
    ), "wait_for_first_measurement should report the event as set."


def test_read_loop_unfiltered_measurement_is_passed_through(
    make_publisher: Callable[[list[dict]], TorquePublisher],
) -> None:
    """Without filters the raw sensor value is stored unchanged."""
    pub = make_publisher([])

    _run_loop_once(pub, 0.75)

    assert pub.get_torque() == 0.75, (
        f"With no filters the raw reading should be stored, got "
        f"{pub.get_torque()}."
    )


def test_read_loop_sensor_failure_warns_and_stores_nothing(
    make_publisher: Callable[[list[dict]], TorquePublisher],
) -> None:
    """A raising sensor logs a warning and leaves the state untouched."""
    pub = make_publisher([])
    pub._episodic_logger = MagicMock()

    _run_loop_once(pub, RuntimeError("sensor exploded"))

    pub._episodic_logger.warning.assert_called_once()
    warning_message = pub._episodic_logger.warning.call_args.args[0]
    assert "sensor exploded" in warning_message, (
        f"The warning should carry the sensor error, got "
        f"{warning_message!r}."
    )
    assert pub.latest_torque is None, (
        f"A failed read must not store a measurement, got "
        f"{pub.latest_torque}."
    )
    assert (
        not pub._first_measurement_event.is_set()
    ), "A failed read must not set the first-measurement event."


def test_get_torque_asserts_before_first_measurement(
    make_publisher: Callable[[list[dict]], TorquePublisher],
) -> None:
    """get_torque refuses to run before any measurement was stored."""
    pub = make_publisher([])

    with pytest.raises(
        AssertionError,
        match=r"get_torque called before any torque was measured",
    ):
        pub.get_torque()

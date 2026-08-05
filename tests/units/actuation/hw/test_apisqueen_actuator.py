"""Hardware-free tests for the Apisqueen serial actuator.

``ActuatorApisqueen`` speaks JSON over a serial port; these tests replace
the port with a mock and pin the protocol around it: the connection
handshake, feedback parsing in its rpm/missing-rpm/bad-JSON branches, the
command round-trip in its success and failure shapes, the speed-only mode
gate, and ``stop()`` zeroing every motor. The loggers are per-instance
attributes, so each path is asserted to write through
``self._summary_logger`` / ``self._episodic_logger``.
"""

from __future__ import annotations

import json
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import serial

from flowgames.actuation import actuator as actuator_module
from flowgames.actuation.hw.apisqueen import actuator as apisqueen_module
from flowgames.actuation.hw.apisqueen.actuator import ActuatorApisqueen
from flowgames.actuation.hw.apisqueen.config import ActuatorConfigApisqueen


def _actuator(n_actuators: int = 2) -> Any:
    """Build an Apisqueen instance without opening a serial port."""
    instance = cast(Any, object.__new__(ActuatorApisqueen))
    instance.config = ActuatorConfigApisqueen(
        name="apisqueen", actuator_model="Apisqueen", n_actuators=n_actuators
    )
    instance.max_actuation_speed = instance.config.max_actuation_speed
    instance._command_state = np.zeros(n_actuators)
    instance._feedback = np.zeros(n_actuators)
    instance._summary_logger = MagicMock()
    instance._episodic_logger = MagicMock()
    instance.serial_connection = MagicMock()
    return instance


def test_init_connects_over_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construction opens the configured port and clears its buffers."""
    monkeypatch.setattr(
        actuator_module, "get_loggers", lambda: (MagicMock(), MagicMock())
    )
    connection = MagicMock()
    connection.is_open = True
    serial_factory = MagicMock(return_value=connection)
    monkeypatch.setattr(apisqueen_module.serial, "Serial", serial_factory)

    actuator = ActuatorApisqueen(
        ActuatorConfigApisqueen(name="apisqueen", actuator_model="Apisqueen")
    )

    assert (
        actuator.serial_connection is connection
    ), "The constructor must keep the serial connection it opened."
    serial_factory.assert_called_once_with(
        actuator.config.port, actuator.config.baud_rate, timeout=1
    )
    connection.readline.assert_called_once()
    connection.flush.assert_called_once()


def test_connect_failure_logs_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A serial failure is logged on the instance and propagated."""
    actuator = _actuator()
    error = serial.SerialException("port is gone")
    monkeypatch.setattr(
        apisqueen_module.serial, "Serial", MagicMock(side_effect=error)
    )

    with pytest.raises(serial.SerialException):
        actuator._connect()

    actuator._summary_logger.error.assert_called_once()


def test_get_feedback_parses_rpm() -> None:
    """An rpm response becomes the feedback array."""
    actuator = _actuator()
    actuator.serial_connection.readline.return_value = json.dumps(
        {"rpm": [10.0, -5.0]}
    ).encode()

    feedback = actuator._get_feedback()

    assert np.array_equal(
        feedback, np.array([10.0, -5.0])
    ), "Feedback must mirror the rpm values the controller reported."


def test_get_feedback_warns_when_rpm_is_missing() -> None:
    """A response without rpm keeps the old feedback and warns."""
    actuator = _actuator()
    actuator.serial_connection.readline.return_value = b'{"status": "ok"}'

    feedback = actuator._get_feedback()

    assert np.array_equal(
        feedback, np.zeros(2)
    ), "Feedback must stay unchanged when the response carries no rpm."
    actuator._episodic_logger.warning.assert_called_once()


def test_get_feedback_raises_on_malformed_rpm_response() -> None:
    """An unparseable rpm response is logged and re-raised."""
    actuator = _actuator()
    actuator.serial_connection.readline.return_value = b"rpm garbage"

    with pytest.raises(json.JSONDecodeError):
        actuator._get_feedback()

    actuator._episodic_logger.error.assert_called_once()


def test_get_feedback_requires_an_open_connection() -> None:
    """Reading feedback without a connection is a hard error."""
    actuator = _actuator()
    actuator.serial_connection = None

    with pytest.raises(ConnectionError):
        actuator._get_feedback()


def test_apply_command_success_updates_command_state() -> None:
    """An acknowledged command becomes the retained command state."""
    actuator = _actuator()
    actuator.serial_connection.readline.return_value = b'{"status": "success"}'

    result = actuator._apply_command({0: 0.5, 1: -0.5})

    assert result == {}, "Hardware commands must not synthesize feedback."
    assert np.array_equal(
        actuator._command_state, np.array([0.5, -0.5])
    ), "The acknowledged command must be retained as the command state."
    actuator._episodic_logger.debug.assert_called_once()


def test_apply_command_rejects_a_statusless_response() -> None:
    """A response without a status field is logged and raised."""
    actuator = _actuator()
    actuator.serial_connection.readline.return_value = b"garbage"

    with pytest.raises(Exception, match="Unexpected response"):
        actuator._apply_command({0: 0.5})

    actuator._episodic_logger.error.assert_called_once()


def test_apply_command_rejects_a_malformed_status_response() -> None:
    """A status response that is not JSON is logged and re-raised."""
    actuator = _actuator()
    actuator.serial_connection.readline.return_value = b'{"status"'

    with pytest.raises(json.JSONDecodeError):
        actuator._apply_command({0: 0.5})

    actuator._episodic_logger.error.assert_called_once()


def test_apply_command_rejects_a_failure_status() -> None:
    """A non-success status is logged and raised, keeping the old state."""
    actuator = _actuator()
    actuator.serial_connection.readline.return_value = b'{"status": "fail"}'

    with pytest.raises(Exception, match="Failed to set actuation"):
        actuator._apply_command({0: 0.5})

    assert np.array_equal(
        actuator._command_state, np.zeros(2)
    ), "A rejected command must not change the retained command state."
    actuator._episodic_logger.error.assert_called_once()


def test_apply_command_requires_an_open_connection() -> None:
    """Applying a command without a connection is a hard error."""
    actuator = _actuator()
    actuator.serial_connection = None

    with pytest.raises(ConnectionError):
        actuator._apply_command({0: 0.5})


def test_set_mode_accepts_only_speed() -> None:
    """Apisqueen supports speed mode and refuses everything else."""
    actuator = _actuator()

    actuator.set_mode("speed")

    actuator._summary_logger.info.assert_called_once()
    with pytest.raises(ValueError, match="Only 'speed' mode"):
        actuator.set_mode("current")


def test_stop_zeroes_every_motor() -> None:
    """Stopping applies a zero command to each configured motor."""
    actuator = _actuator(n_actuators=3)
    actuator.serial_connection.is_open = True
    actuator.apply = MagicMock()

    actuator.stop()

    actuator.apply.assert_called_once_with({0: 0.0, 1: 0.0, 2: 0.0})
    actuator._summary_logger.info.assert_called_once()


def test_stop_requires_an_open_connection() -> None:
    """Stopping without an open connection is a hard error."""
    actuator = _actuator()
    actuator.serial_connection.is_open = False

    with pytest.raises(ConnectionError):
        actuator.stop()

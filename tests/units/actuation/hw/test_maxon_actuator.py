"""Hardware-free tests for the Maxon EPOS actuator.

The dispatch half pins normalized speed/current/position commands,
physical-unit tolerances and bounded waits. The EPOS half replaces the
vendor library with a mock and pins construction, ``setup``'s port
resolution and failure handling, the velocity outlier filter, and the
device error listing -- each asserted to log through the per-instance
``self._summary_logger`` / ``self._episodic_logger``.
"""

from __future__ import annotations

from ctypes import c_uint
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import serial

from flowgames.actuation import actuator as actuator_module
from flowgames.actuation.hw.maxon import actuator as maxon_module
from flowgames.actuation.hw.maxon.actuator import ActuatorMaxon
from flowgames.actuation.hw.maxon.config import ActuatorConfigMaxon


def _actuator(mode: str = "speed") -> Any:
    """Build a Maxon instance without opening the vendor EPOS library."""
    actuator = cast(Any, object.__new__(ActuatorMaxon))
    actuator.mode = mode
    actuator.max_actuation_speed = 100.0
    actuator.max_actuation_current = 2000.0
    actuator.position_min = 10.0
    actuator.position_max = 30.0
    actuator.wait_timeout_s = 0.5
    return actuator


def test_apply_command_empty_is_a_no_op() -> None:
    """The base actuator contract accepts an empty command mapping."""
    actuator = _actuator()
    actuator._dispatch_normalized_command = MagicMock()

    assert actuator._apply_command({}) == {}, "Empty command output changed."
    actuator._dispatch_normalized_command.assert_not_called()


@pytest.mark.parametrize("wait", [False, True])
def test_apply_command_dispatches_first_value_and_optionally_waits(
    wait: bool,
) -> None:
    """One normalized value is dispatched and waiting is explicitly opt-in."""
    actuator = _actuator()
    actuator._dispatch_normalized_command = MagicMock()
    actuator._wait_for_command = MagicMock()

    result = actuator._apply_command(
        {7: 0.25, 8: 0.75}, wait=wait, tolerance=0.1
    )

    assert result == {}, "Hardware commands should not synthesize feedback."
    actuator._dispatch_normalized_command.assert_called_once_with(0.25)
    if wait:
        actuator._wait_for_command.assert_called_once_with(0.25, 0.1)
    else:
        actuator._wait_for_command.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "method_name"),
    [
        ("speed", "_apply_velocity"),
        ("current", "_apply_current"),
        ("position", "_apply_position"),
    ],
)
def test_dispatch_normalized_command_routes_by_mode(
    mode: str, method_name: str
) -> None:
    """Each supported mode calls exactly its dedicated hardware adapter."""
    actuator = _actuator(mode)
    actuator._apply_velocity = MagicMock()
    actuator._apply_current = MagicMock()
    actuator._apply_position = MagicMock()

    actuator._dispatch_normalized_command(-0.4)

    getattr(actuator, method_name).assert_called_once_with(-0.4)
    called = sum(
        method.call_count
        for method in (
            actuator._apply_velocity,
            actuator._apply_current,
            actuator._apply_position,
        )
    )
    assert called == 1, "A command must reach exactly one mode adapter."


def test_dispatch_normalized_command_rejects_unknown_mode() -> None:
    """An invalid runtime mode cannot silently drop a hardware command."""
    with pytest.raises(RuntimeError, match="Unhandled actuation mode"):
        _actuator("torque")._dispatch_normalized_command(0.1)


@pytest.mark.parametrize(
    ("mode", "feedback", "command", "expected"),
    [
        ("speed", 51.0, 0.5, True),
        ("speed", 60.0, 0.5, False),
        ("current", -990.0, -0.5, True),
        ("position", 25.1, 0.5, True),
    ],
)
def test_command_reached_uses_mode_specific_physical_scale(
    mode: str,
    feedback: float,
    command: float,
    expected: bool,
) -> None:
    """Normalized tolerance is scaled into each mode's physical units."""
    result = _actuator(mode)._command_reached(feedback, command, 0.02)

    assert result is expected, "Mode-specific target/tolerance was mis-scaled."


def test_command_reached_rejects_unknown_mode() -> None:
    """Feedback comparison rejects an impossible runtime mode."""
    with pytest.raises(RuntimeError, match="Unhandled actuation mode"):
        _actuator("torque")._command_reached(0.0, 0.0, 0.1)


def test_wait_for_command_returns_on_first_in_tolerance_sample() -> None:
    """An already-reached target performs no sleep or deadline polling."""
    actuator = _actuator()
    actuator.get_feedback = MagicMock(return_value=[50.0])
    actuator._command_reached = MagicMock(return_value=True)

    actuator._wait_for_command(0.5, 0.01)

    actuator.get_feedback.assert_called_once_with()
    actuator._command_reached.assert_called_once_with(50.0, 0.5, 0.01)


def test_wait_for_command_times_out_with_mode_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked motor raises at its configured monotonic deadline."""
    actuator = _actuator()
    actuator.get_feedback = MagicMock(return_value=[0.0])
    actuator._command_reached = MagicMock(return_value=False)
    clock = iter([1.0, 1.5])
    monkeypatch.setattr(maxon_module.time, "perf_counter", lambda: next(clock))
    sleep = MagicMock()
    monkeypatch.setattr(maxon_module.time, "sleep", sleep)

    with pytest.raises(TimeoutError, match=r"speed state within 0.50s"):
        actuator._wait_for_command(1.0, 0.01)

    sleep.assert_not_called()


def _instrumented_actuator(mode: str = "speed") -> Any:
    """A ``_actuator`` with mock loggers and EPOS plumbing attached."""
    actuator = _actuator(mode)
    actuator._summary_logger = MagicMock()
    actuator._episodic_logger = MagicMock()
    actuator.epos = MagicMock()
    actuator.error_code = c_uint(0)
    actuator.device_error_code = c_uint(0)
    actuator.NodeID = 1
    actuator.keyhandle = MagicMock()
    actuator.device_name = "EPOS2"
    actuator.protocol_stack_name = "MAXON SERIAL V2"
    actuator.interface_name = "USB"
    actuator.interface_id = "USB9"
    actuator.use_real_position_mode = False
    return actuator


def test_init_loads_the_epos_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construction resolves the library and defers I/O to ``setup``."""
    summary = MagicMock()
    monkeypatch.setattr(
        actuator_module, "get_loggers", lambda: (summary, MagicMock())
    )
    monkeypatch.setattr(maxon_module.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(maxon_module.cdll, "LoadLibrary", MagicMock())
    epos = MagicMock()
    monkeypatch.setattr(maxon_module, "CDLL", MagicMock(return_value=epos))
    setup = MagicMock()
    monkeypatch.setattr(ActuatorMaxon, "setup", setup)

    actuator = ActuatorMaxon(
        ActuatorConfigMaxon(name="maxon", actuator_model="Maxon")
    )

    assert actuator.epos is epos, "The loaded EPOS library must be kept."
    setup.assert_called_once_with()
    summary.info.assert_any_call("Initializing Maxon motor...")


def test_handle_maxon_returns_raises_and_logs_on_failure() -> None:
    """A zero return logs the error with its code and raises."""
    actuator = _instrumented_actuator()

    with pytest.raises(serial.SerialException):
        actuator.handle_maxon_returns(
            ret=0,
            error_code=c_uint(7),
            error_msg="Library call failed.",
            success_message="unused",
        )

    assert (
        actuator._summary_logger.error.call_count == 2
    ), "A failure must log the message and the error code."


def test_handle_maxon_returns_logs_success() -> None:
    """A nonzero return logs the success message at debug level."""
    actuator = _instrumented_actuator()

    actuator.handle_maxon_returns(
        ret=1,
        error_code=c_uint(0),
        error_msg="unused",
        success_message="Call succeeded.",
    )

    actuator._summary_logger.debug.assert_called_once_with("Call succeeded.")


def test_setup_resolves_the_reported_port_and_completes() -> None:
    """A stale port hint is replaced by the one the library reports."""
    actuator = _instrumented_actuator()
    actuator._select_epos_ports = MagicMock(return_value=["USB0"])

    actuator.setup()

    assert (
        actuator.interface_id == "USB0"
    ), "The port must come from the library, not from the tty-derived hint."
    actuator._summary_logger.info.assert_any_call(
        "Device setup completed successfully."
    )


def test_setup_warns_when_multiple_ports_disagree() -> None:
    """Several reported ports without the hint fall back to the first."""
    actuator = _instrumented_actuator()
    actuator._select_epos_ports = MagicMock(return_value=["USB0", "USB1"])

    actuator.setup()

    assert (
        actuator.interface_id == "USB0"
    ), "The first reported port must win when the hint is not among them."
    actuator._summary_logger.warning.assert_called_once()


def test_setup_raises_when_the_device_cannot_be_opened() -> None:
    """A failed open logs the error code and raises."""
    actuator = _instrumented_actuator()
    actuator._select_epos_ports = MagicMock(return_value=["USB9"])
    actuator.epos.VCS_OpenDevice.return_value = 0

    with pytest.raises(serial.SerialException, match="Failed to open"):
        actuator.setup()

    assert (
        actuator._summary_logger.error.call_count == 2
    ), "A failed open must log the failure and the error code."


def test_position_loop_stops_at_the_target() -> None:
    """A trusted in-tolerance read stops the motor and exits the loop."""
    actuator = _instrumented_actuator()
    actuator._get_position_timed = MagicMock(return_value=(0.5, 0.0))
    actuator._apply_velocity = MagicMock()

    actuator.set_position_using_velocity_mode(0.5, tolerance=0.01)

    actuator._apply_velocity.assert_called_once_with(0.0)
    actuator._summary_logger.debug.assert_called_once()


def test_apply_velocity_logs_dispatch_errors() -> None:
    """A failing velocity write is logged, not propagated."""
    actuator = _instrumented_actuator()
    actuator.set_velocity = MagicMock(side_effect=RuntimeError("bus down"))

    actuator._apply_velocity(0.5)

    actuator._summary_logger.warning.assert_called_once()


def test_velocity_outliers_fall_back_to_the_last_good_sample() -> None:
    """Two implausible reads in a row yield the last good velocity."""
    actuator = _instrumented_actuator()
    actuator._last_good_velocity = 42
    actuator._vel_outlier_factor = 2.0
    actuator._get_velocity = MagicMock(side_effect=[300, 500])

    result = actuator._get_velocity_filtered()

    assert np.array_equal(
        result, np.array([42.0])
    ), "An outlier pair must fall back to the last good velocity."
    assert (
        actuator._episodic_logger.warning.call_count == 2
    ), "Both the re-read and the fallback must be logged."


def test_read_device_errors_reports_a_failed_count_read() -> None:
    """A failing error-count read is logged and aborts the listing."""
    actuator = _instrumented_actuator()
    actuator.epos.VCS_GetNbOfDeviceError.return_value = 0

    actuator.read_device_errors()

    actuator._summary_logger.error.assert_called_once()


def test_read_device_errors_reports_a_clean_history() -> None:
    """Zero recorded errors log a debug line and nothing else."""
    actuator = _instrumented_actuator()

    actuator.read_device_errors(tag="probe")

    actuator._summary_logger.debug.assert_called_once()
    actuator._summary_logger.warning.assert_not_called()


def test_read_device_errors_lists_each_recorded_error() -> None:
    """Every recorded device error is read and logged."""
    actuator = _instrumented_actuator()

    def _two_errors(
        _keyhandle: Any, _node: Any, nb_ref: Any, _error_ref: Any
    ) -> int:
        """Report two recorded errors through the by-reference count."""
        nb_ref._obj.value = 2
        return 1

    actuator.epos.VCS_GetNbOfDeviceError.side_effect = _two_errors

    actuator.read_device_errors(tag="probe")

    assert (
        actuator._summary_logger.warning.call_count == 3
    ), "The header and one line per recorded error must be logged."

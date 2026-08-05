"""Hardware-free tests for Maxon's normalized command dispatch and waiting."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from flowgames.actuation.hw.maxon import actuator as maxon_module
from flowgames.actuation.hw.maxon.actuator import ActuatorMaxon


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

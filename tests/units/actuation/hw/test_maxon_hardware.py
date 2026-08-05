"""Tests for the Maxon EPOS driver against a fake command library.

Until now this driver was only ever reached through
``object.__new__(ActuatorMaxon)``, which skips ``__init__`` and therefore
every line that talks to the controller. These build a real actuator on
:mod:`tests.support.fake_epos`, so construction, port resolution, mode
dispatch, setpoint scaling and the wait-for-setpoint loop all execute.

The fake is an ideal controller -- a commanded value is the value read
back -- which is what makes the wait path meaningful: it converges, so a
test can tell "reached the setpoint" apart from "timed out".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import serial

from flowgames.actuation.hw.maxon.actuator import ActuatorMaxon
from flowgames.actuation.hw.maxon.config import ActuatorConfigMaxon
from tests.support.fake_epos import FakeEpos, patch_epos

_LIBRARY_PATH = "/fake/lib/libEposCmd.so"


@pytest.fixture
def make_maxon(monkeypatch: pytest.MonkeyPatch, spy_logger: Any) -> Any:
    """Factory building a real ActuatorMaxon on a fake EPOS library."""

    def _make(
        fake: FakeEpos | None = None, **config_kwargs: Any
    ) -> tuple[Any, FakeEpos]:
        library = fake if fake is not None else FakeEpos()
        patch_epos(monkeypatch, library, _LIBRARY_PATH)

        config_kwargs.setdefault("actuation_mode", "speed")
        config_kwargs.setdefault("max_actuation_speed", 100.0)
        config_kwargs.setdefault("max_actuation_current", 500.0)
        actuator = ActuatorMaxon(
            ActuatorConfigMaxon(
                name="maxon",
                actuator_model="Maxon",
                epos_library_path=_LIBRARY_PATH,
                **config_kwargs,
            )
        )
        return actuator, library

    return _make


def test_setup_opens_and_enables_the_device(make_maxon: Any) -> None:
    """Construction resolves a port, opens the device and enables it."""
    _, epos = make_maxon()

    assert epos.opened_port == "USB0", (
        "The driver must open the port the library reported, got "
        f"{epos.opened_port}"
    )
    assert epos.enabled, "Setup must leave the power stage enabled"
    assert (
        "VCS_ClearFault" in epos.calls
    ), f"Setup must clear latched faults first, got {epos.calls}"


def test_setup_prefers_the_library_port_over_the_config_hint(
    make_maxon: Any,
) -> None:
    """The tty-derived hint loses to what the library actually reports.

    The EPOS D2XX index is independent of the kernel's ttyUSBN number, so
    trusting the hint opens a port that may not be the motor.
    """
    _, epos = make_maxon(FakeEpos(ports=["USB2"]), port="/dev/ttyUSB0")

    assert (
        epos.opened_port == "USB2"
    ), f"The library's port must win over the hint, got {epos.opened_port}"


def test_setup_fails_when_no_device_is_reported(make_maxon: Any) -> None:
    """No EPOS port means no motor, which must not look like success."""
    with pytest.raises(serial.SerialException, match="No EPOS2 device found"):
        make_maxon(FakeEpos(ports=[]))


def test_setup_fails_when_the_device_will_not_open(make_maxon: Any) -> None:
    """A refused open is reported rather than leaving a null handle."""
    with pytest.raises(serial.SerialException, match="Failed to open"):
        make_maxon(FakeEpos(open_succeeds=False))


def test_missing_library_is_reported_with_its_path(
    monkeypatch: pytest.MonkeyPatch, spy_logger: Any
) -> None:
    """An absent vendor library fails with the path it looked for."""
    patch_epos(monkeypatch, FakeEpos(), "/some/other/path.so")

    with pytest.raises(FileNotFoundError, match=_LIBRARY_PATH):
        ActuatorMaxon(
            ActuatorConfigMaxon(
                name="maxon",
                actuator_model="Maxon",
                epos_library_path=_LIBRARY_PATH,
            )
        )


@pytest.mark.parametrize(
    ("mode", "expected_call"),
    [
        ("speed", "VCS_ActivateVelocityMode"),
        ("current", "VCS_ActivateCurrentMode"),
        ("position", "VCS_ActivateProfilePositionMode"),
    ],
)
def test_each_mode_activates_its_controller(
    make_maxon: Any, mode: str, expected_call: str
) -> None:
    """Every supported mode reaches the matching EPOS activation."""
    _, epos = make_maxon(actuation_mode=mode)

    assert (
        expected_call in epos.calls
    ), f"Mode '{mode}' must activate via {expected_call}, got {epos.calls}"


def test_an_unsupported_mode_is_rejected_by_the_config() -> None:
    """A mode EPOS has no controller for never reaches the driver.

    ActuatorConfig accepts exactly the three modes EPOS drives, so the
    config is where an unsupported one is refused; the driver used to
    re-check it, which could never fire.
    """
    with pytest.raises(ValueError, match="Unsupported actuation mode"):
        ActuatorConfigMaxon(
            name="maxon",
            actuator_model="Maxon",
            epos_library_path=_LIBRARY_PATH,
            actuation_mode="torque",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("position_min", "position_max"),
    [(-0.1, 1.0), (0.0, 1.5), (0.8, 0.2)],
)
def test_position_bounds_are_rejected_by_the_config(
    position_min: float, position_max: float
) -> None:
    """Position bounds are normalized and ordered, and the config says so."""
    with pytest.raises(ValueError, match="position_min < position_max"):
        ActuatorConfigMaxon(
            name="maxon",
            actuator_model="Maxon",
            epos_library_path=_LIBRARY_PATH,
            position_min=position_min,
            position_max=position_max,
        )


@pytest.mark.parametrize(
    ("command", "expected_rpm"),
    [(1.0, 100), (0.5, 50), (0.0, 0), (-0.25, -25)],
)
def test_a_speed_command_scales_to_rpm(
    make_maxon: Any, command: float, expected_rpm: int
) -> None:
    """A normalized command reaches the wire as integer RPM."""
    actuator, epos = make_maxon(max_actuation_speed=100.0)

    actuator.apply({0: command})

    assert (
        epos.velocity == expected_rpm
    ), f"{command} of 100 RPM must send {expected_rpm}, got {epos.velocity}"


def test_a_speed_command_is_clipped_to_the_configured_maximum(
    make_maxon: Any,
) -> None:
    """EPOS drives integer RPM, so the scaled value is clipped, not wrapped."""
    actuator, epos = make_maxon(max_actuation_speed=100.0)

    actuator._apply_velocity(5.0)

    assert (
        epos.velocity == 100
    ), f"An over-range command must clip to the maximum, got {epos.velocity}"


def test_a_current_command_scales_to_milliamps(make_maxon: Any) -> None:
    """A normalized command reaches the wire as integer mA."""
    actuator, epos = make_maxon(
        actuation_mode="current", max_actuation_current=500.0
    )

    actuator.apply({0: 0.4})

    assert (
        epos.current == 200
    ), f"0.4 of 500 mA must send 200, got {epos.current}"


def test_feedback_reports_what_the_controller_holds(make_maxon: Any) -> None:
    """Feedback is read from the device, not from the last command sent."""
    actuator, epos = make_maxon(max_actuation_speed=100.0)
    epos.velocity = 37

    assert np.allclose(
        actuator.get_feedback(), [37.0]
    ), f"Feedback must come from the device, got {actuator.get_feedback()}"


def test_apply_with_wait_returns_once_the_setpoint_is_reached(
    make_maxon: Any,
) -> None:
    """The wait loop ends when feedback matches, without hitting the timeout."""
    actuator, epos = make_maxon(max_actuation_speed=100.0, wait_timeout_s=2.0)

    actuator.apply({0: 0.5}, wait=True)

    assert (
        epos.velocity == 50
    ), f"The setpoint must still be commanded, got {epos.velocity}"


def test_apply_with_wait_times_out_when_the_motor_never_arrives(
    make_maxon: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A motor that never reaches its setpoint raises instead of hanging."""
    actuator, epos = make_maxon(max_actuation_speed=100.0, wait_timeout_s=0.05)

    # A controller that ignores what it is told never converges.
    monkeypatch.setattr(
        type(epos),
        "VCS_SetVelocityMust",
        lambda self, *a, **k: 1,
    )

    with pytest.raises(TimeoutError, match="did not reach the commanded"):
        actuator.apply({0: 0.5}, wait=True)


def test_stop_commands_zero_velocity(make_maxon: Any) -> None:
    """stop() brings the motor to rest but leaves the drive enabled.

    Dropping the power stage is ``close()``'s job; a stopped motor stays
    enabled so the next command does not have to re-enable it.
    """
    actuator, epos = make_maxon(max_actuation_speed=100.0)
    actuator.apply({0: 0.5})

    actuator.stop()

    assert epos.velocity == 0, f"stop() must command zero, got {epos.velocity}"
    assert epos.enabled, "stop() must not disable the drive; close() does that"


def test_close_disables_and_closes_the_device(make_maxon: Any) -> None:
    """Closing releases the controller so a later run can open it."""
    actuator, epos = make_maxon()

    actuator.close()

    assert not epos.enabled, "close() must disable before releasing"
    assert epos.closed, "close() must release the device handle"


def test_an_empty_command_touches_nothing(make_maxon: Any) -> None:
    """The empty-dict contract holds here as it does for every backend."""
    actuator, epos = make_maxon()
    before = epos.velocity

    actuator.apply({})

    assert (
        epos.velocity == before
    ), f"An empty command must not move the motor, got {epos.velocity}"

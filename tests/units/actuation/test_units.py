"""The shared actuator command/feedback unit convention.

``flowgames.actuation.units`` is the one place the overlay of a
normalized command and its native-unit feedback is defined; the browser
viewers and the hardware dashboard all take their series scales from
:func:`overlay_scales`. The convention only holds if every backend
reports feedback in the hardware unit, so these tests also pin that for
the sim speed backends (the fork where the sim echoed the normalized
command while hardware reported RPM is issue #173).
"""

from __future__ import annotations

import pytest

from flowgames.actuation.hw.maxon.config import ActuatorConfigMaxon
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.sim.maxon import ActuatorSimMaxon
from flowgames.actuation.sim.myactuator import ActuatorSimMyActuator
from flowgames.actuation.units import overlay_scales


def test_native_axis_scales() -> None:
    """On the native axis the command is scaled up, the feedback kept."""
    assert overlay_scales(150.0) == (150.0, 1.0), (
        "The native axis scales the normalized command by the cap and"
        " leaves the native feedback alone."
    )


def test_normalized_axis_scales() -> None:
    """On the normalized axis the feedback is scaled down instead."""
    cmd_scale, fb_scale = overlay_scales(150.0, normalized_axis=True)
    assert cmd_scale == pytest.approx(
        1.0
    ), f"The normalized axis keeps the command, got {cmd_scale}"
    assert fb_scale == pytest.approx(1.0 / 150.0), (
        f"The normalized axis divides the feedback by the cap, got"
        f" {fb_scale}"
    )


def test_non_positive_cap_is_rejected() -> None:
    """A zero or negative cap cannot scale anything."""
    for cap in (0.0, -100.0):
        with pytest.raises(ValueError, match="positive"):
            overlay_scales(cap)


def test_maxon_sim_reports_the_hardware_unit() -> None:
    """The Maxon sim reports speed feedback in RPM, like the EPOS."""
    actuator = ActuatorSimMaxon(
        ActuatorConfigMaxon(name="maxon", actuator_model="Maxon")
    )
    actuator.apply({0: 0.4})
    rpm = 0.4 * float(actuator.config.max_actuation_speed)
    assert actuator.get_feedback()[0] == pytest.approx(rpm), (
        "Sim feedback must be in the hardware unit (RPM), got"
        f" {actuator.get_feedback()}"
    )


def test_myactuator_sim_reports_the_hardware_unit() -> None:
    """The MyActuator sim reports speed feedback in RPM, like the CAN bus."""
    actuator = ActuatorSimMyActuator(
        ActuatorConfigMyActuator(
            name="motors",
            actuator_model="MyActuator",
            motor_ids=(1, 19),
            max_actuation_speed=(150.0, 800.0),
        )
    )
    actuator.apply({1: 0.5, 19: 1.0})
    feedback = actuator.get_feedback()
    assert feedback[0] == pytest.approx(
        75.0
    ), f"Sim feedback must be in RPM per motor, got {feedback}"
    assert feedback[1] == pytest.approx(
        800.0
    ), f"Sim feedback must be in RPM per motor, got {feedback}"


def test_native_feedback_overlays_the_scaled_command() -> None:
    """The scales close the loop: scaled command equals scaled feedback.

    An ideal sim tracker driven at a normalized command must land exactly
    on the commanded line under the shared scales, on either axis -- this
    is the invariant every viewer panel and dashboard plot relies on.
    """
    actuator = ActuatorSimMaxon(
        ActuatorConfigMaxon(name="maxon", actuator_model="Maxon")
    )
    command = 0.6
    actuator.apply({0: command})
    feedback = float(actuator.get_feedback()[0])
    for normalized_axis in (False, True):
        cmd_scale, fb_scale = overlay_scales(
            float(actuator.config.max_actuation_speed),
            normalized_axis=normalized_axis,
        )
        assert command * cmd_scale == pytest.approx(feedback * fb_scale), (
            "The overlay must put command and feedback on one axis"
            f" (normalized_axis={normalized_axis})."
        )

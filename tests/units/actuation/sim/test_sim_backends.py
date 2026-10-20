"""Tests for the per-model simulated actuator backends.

``ActuatorSim`` is the generic ideal tracker; these three subclasses add
what their hardware counterpart is shaped like -- Maxon's single motor,
Apisqueen's ``n_actuators`` array, and MyActuator's CAN-id addressing.
Each is exercised for its feedback shape, the command it publishes, the
mode it accepts, and the mode it refuses, so a sim backend cannot drift
from the hardware contract it stands in for.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.hw.apisqueen.config import ActuatorConfigApisqueen
from flowgames.actuation.hw.maxon.config import ActuatorConfigMaxon
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.sim.apisqueen import ActuatorSimApisqueen
from flowgames.actuation.sim.ideal import ActuatorSim
from flowgames.actuation.sim.maxon import ActuatorSimMaxon
from flowgames.actuation.sim.myactuator import ActuatorSimMyActuator


@pytest.fixture
def maxon() -> ActuatorSimMaxon:
    """A simulated Maxon actuator on its default single node."""
    return ActuatorSimMaxon(
        ActuatorConfigMaxon(name="maxon", actuator_model="Maxon")
    )


@pytest.fixture
def apisqueen() -> ActuatorSimApisqueen:
    """A simulated Apisqueen actuator driving three motors."""
    return ActuatorSimApisqueen(
        ActuatorConfigApisqueen(
            name="apisqueen", actuator_model="Apisqueen", n_actuators=3
        )
    )


def _myactuator(
    motor_ids: tuple[int, ...] = (1, 2),
    max_actuation_speed: float | tuple[float, ...] = 60.0,
) -> ActuatorSimMyActuator:
    """Build a simulated MyActuator over the given CAN ids."""
    return ActuatorSimMyActuator(
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=motor_ids,
            max_actuation_speed=max_actuation_speed,
        )
    )


def test_maxon_feedback_is_a_single_motor(maxon: ActuatorSimMaxon) -> None:
    """Maxon drives one node, so its feedback array holds one value."""
    assert maxon._feedback.shape == (
        1,
    ), f"A Maxon node reports one value, got {maxon._feedback.shape}"


def test_maxon_apply_publishes_the_command(maxon: ActuatorSimMaxon) -> None:
    """The applied command is stored and echoed on the sim publish topic."""
    published = maxon._apply_command({0: 0.5})

    assert maxon._applied[0] == pytest.approx(
        0.5
    ), f"The command must be stored as applied, got {maxon._applied}"
    assert published == {
        maxon.config.sim_publish_topic: {0: 0.5}
    }, f"The command must be echoed for the sim bus, got {published}"


def test_maxon_speed_feedback_is_rpm(maxon: ActuatorSimMaxon) -> None:
    """Speed feedback is the command scaled to RPM, the hardware unit.

    The EPOS reports velocity in RPM; the sim must report the same unit
    so no consumer branches on the backend. Two consecutive reads must
    agree: ``get_feedback`` caches its result, and deriving the scaled
    value from that cache would compound the scale on every read.
    """
    maxon.apply({0: 0.5})
    rpm = 0.5 * float(maxon.config.max_actuation_speed)
    first = maxon.get_feedback()
    assert first[0] == pytest.approx(
        rpm
    ), f"Speed feedback must be in RPM, got {first}"
    second = maxon.get_feedback()
    assert second[0] == pytest.approx(
        rpm
    ), f"A repeated read must not re-scale the feedback, got {second}"


@pytest.mark.parametrize("mode", ["speed", "current", "position"])
def test_maxon_accepts_every_supported_mode(
    maxon: ActuatorSimMaxon, mode: str
) -> None:
    """EPOS drives speed, current and position, so the sim must too."""
    maxon.set_mode(mode)


def test_maxon_rejects_an_unsupported_mode(maxon: ActuatorSimMaxon) -> None:
    """A mode the hardware cannot enter must not pass in simulation."""
    with pytest.raises(ValueError, match="Unsupported actuation mode"):
        maxon.set_mode("torque")


def test_apisqueen_feedback_matches_the_motor_count(
    apisqueen: ActuatorSimApisqueen,
) -> None:
    """Apisqueen sizes its feedback from ``n_actuators``."""
    assert apisqueen._feedback.shape == (
        3,
    ), f"Three motors report three values, got {apisqueen._feedback.shape}"


def test_apisqueen_apply_publishes_the_command(
    apisqueen: ActuatorSimApisqueen,
) -> None:
    """Every commanded motor is echoed on the sim publish topic."""
    command = {0: 0.5, 1: -0.25, 2: 0.0}

    published = apisqueen._apply_command(command)

    assert published == {
        apisqueen.config.sim_publish_topic: command
    }, f"The command must be echoed for the sim bus, got {published}"


def test_apisqueen_rejects_a_non_speed_mode(
    apisqueen: ActuatorSimApisqueen,
) -> None:
    """Apisqueen is speed-only on hardware, so the sim refuses the rest."""
    apisqueen.set_mode("speed")

    with pytest.raises(ValueError, match="Only 'speed' mode is supported"):
        apisqueen.set_mode("position")


def test_myactuator_keeps_a_command_already_keyed_by_can_id() -> None:
    """A command whose keys are all motor ids is addressed, not positional."""
    actuator = _myactuator(motor_ids=(1, 2))

    assert actuator._remap_command({1: 0.5, 2: -0.5}) == {
        1: 0.5,
        2: -0.5,
    }, "A fully motor-id-keyed command must pass through unchanged"


def test_myactuator_remaps_positional_keys_to_can_ids() -> None:
    """Agents index motors from zero; the backend addresses them by id."""
    actuator = _myactuator(motor_ids=(3, 7))

    assert actuator._remap_command({0: 0.5, 1: -0.5}) == {
        3: 0.5,
        7: -0.5,
    }, "Positional keys must map through motor_ids order"


def test_myactuator_remap_leaves_an_empty_command_alone() -> None:
    """An empty command addresses nothing and must stay empty."""
    actuator = _myactuator()

    assert (
        actuator._remap_command({}) == {}
    ), "An empty command must remain empty rather than fabricate motors"


def test_myactuator_remap_drops_positions_past_the_motor_count() -> None:
    """A positional key with no motor behind it addresses nothing."""
    actuator = _myactuator(motor_ids=(3, 7))

    assert actuator._remap_command({0: 0.5, 5: 1.0}) == {
        3: 0.5
    }, "A position beyond motor_ids must be dropped, not raise or wrap"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("speed", [60, -30]), ("current", [50, -25]), ("position", [1, 0.25])],
)
def test_myactuator_feedback_is_rpm_per_motor(mode, expected) -> None:
    """Simulation returns RPM, mA or revolutions for normalized commands."""
    actuator = _myactuator(motor_ids=(1, 2), max_actuation_speed=60.0)

    actuator.set_mode(mode)
    actuator._apply_command({0: 1.0, 1: -0.5})

    assert np.allclose(
        actuator._get_feedback(), expected
    ), f"Feedback must use mode-specific units, got {actuator._get_feedback()}"


def test_myactuator_feedback_scales_each_motor_by_its_own_maximum() -> None:
    """A per-motor speed table scales each motor by its own limit."""
    actuator = _myactuator(motor_ids=(1, 2), max_actuation_speed=(10.0, 100.0))

    actuator._apply_command({1: 1.0, 2: 1.0})

    assert np.allclose(
        actuator._get_feedback(), [10.0, 100.0]
    ), f"Each motor uses its own limit, got {actuator._get_feedback()}"


def test_myactuator_feedback_is_ordered_by_motor_ids() -> None:
    """Feedback follows ``motor_ids`` order, not command insertion order."""
    actuator = _myactuator(motor_ids=(3, 7), max_actuation_speed=100.0)

    actuator._apply_command({7: 0.5, 3: 0.25})

    assert np.allclose(
        actuator._get_feedback(), [25.0, 50.0]
    ), f"Feedback must follow motor_ids order, got {actuator._get_feedback()}"


def test_myactuator_apply_returns_nothing_to_publish() -> None:
    """MyActuator publishes no sim echo, unlike the other two backends."""
    actuator = _myactuator()

    assert (
        actuator._apply_command({0: 0.5}) == {}
    ), "The MyActuator sim backend must return the empty publish contract"


def test_myactuator_rejects_an_unknown_mode() -> None:
    """MyActuator rejects modes unsupported by the driver."""
    actuator = _myactuator()
    actuator.set_mode("speed")

    with pytest.raises(ValueError, match="Unsupported actuation mode"):
        actuator.set_mode("torque")


def test_ideal_set_mode_logs_through_the_instance() -> None:
    """The generic sim backend accepts any mode and logs it per instance."""
    actuator = ActuatorSim(ActuatorConfig(name="ideal"))
    actuator._summary_logger = MagicMock()

    actuator.set_mode("position")

    actuator._summary_logger.info.assert_called_once_with(
        "Setting simulated actuator mode to: position"
    )

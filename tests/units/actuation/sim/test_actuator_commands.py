"""Tests for simulated actuator command semantics.

Verifies initial feedback shape, round-trip of dict commands, defensive
copying of returned arrays, stop() clearing, range enforcement at the
Actuator base class, and that detect_port returns no ports in simulation.
"""

import numpy as np
import pytest

from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.sim.ideal import ActuatorSim


@pytest.fixture()
def actuator() -> ActuatorSim:
    """Returns a simulated actuator with the new (minimal) ActuatorConfig."""
    cfg = ActuatorConfig(
        name="flowgames.actuation.sim",
        actuator_model="MyActuator",
        actuation_mode="speed",
        max_attempts=10,
    )
    return ActuatorSim(cfg)


def test_initial_feedback_empty(actuator: ActuatorSim) -> None:
    """Initial feedback is an empty ndarray before any apply()."""
    fb = actuator.get_feedback()
    assert isinstance(
        fb, np.ndarray
    ), f"Expected ndarray, got {type(fb).__name__}"
    assert fb.shape == (0,), f"Expected empty shape (0,), got {fb.shape}"


def test_apply_stores_values_in_order(actuator: ActuatorSim) -> None:
    """apply() stores dict values as the feedback array in insertion order."""
    actuator.apply({0: 0.1, 1: 0.0, 2: -0.1})
    fb = actuator.get_feedback()
    assert np.allclose(
        fb, [0.1, 0.0, -0.1]
    ), f"Expected [0.1, 0.0, -0.1], got {fb.tolist()}"


def test_apply_overwrites(actuator: ActuatorSim) -> None:
    """A second apply() replaces the previous feedback."""
    actuator.apply({0: 0.1, 1: 0.0, 2: 0.0})
    actuator.apply({0: 0.0, 1: -0.1, 2: 0.0})
    assert np.allclose(
        actuator.get_feedback(), [0.0, -0.1, 0.0]
    ), "Second apply should fully overwrite the feedback array."


def test_get_feedback_returns_copy(actuator: ActuatorSim) -> None:
    """Mutating the returned feedback array does not affect internal state."""
    actuator.apply({0: 0.1, 1: 0.2, 2: 0.3})
    fb = actuator.get_feedback()
    fb[0] = 999.0
    assert (
        actuator.get_feedback()[0] == 0.1
    ), "get_feedback() should return a defensive copy."


@pytest.mark.parametrize("bad_value", [1.5, -1.5, 2.0])
def test_apply_rejects_out_of_range(
    actuator: ActuatorSim, bad_value: float
) -> None:
    """Base Actuator.apply() rejects values with abs > 1.0."""
    with pytest.raises(ValueError):
        actuator.apply({0: bad_value})


def test_stop_zeros_feedback(actuator: ActuatorSim) -> None:
    """stop() zeros the current feedback (for the current width)."""
    actuator.apply({0: 0.5, 1: -0.3})
    actuator.stop()
    assert np.allclose(
        actuator.get_feedback(), [0.0, 0.0]
    ), "stop() should zero the existing feedback entries."


def test_detect_port_empty() -> None:
    """detect_port() returns an empty list in simulation."""
    ports = ActuatorSim.detect_port()
    assert isinstance(ports, list), f"Expected list, got {type(ports).__name__}"
    assert ports == [], f"Expected [], got {ports}"

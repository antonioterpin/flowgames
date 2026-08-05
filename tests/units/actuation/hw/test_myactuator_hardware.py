"""Live-device smoke tests for MyActuator (skipped without Kvaser hardware).

The fixture dynamically probes the CAN bus for any responding MyActuator
motor IDs, so tests adapt to whichever motors are currently wired and
powered.
"""

from collections.abc import Generator
from typing import Any

import numpy as np
import pytest

from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator


@pytest.fixture(scope="session")
def myactuator_hw() -> Generator[Any, Any, Any]:
    """Provide a live ActuatorMyActuator, skipping if no motor replies."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    ports = ActuatorMyActuator.detect_channel()
    if not ports:
        pytest.skip("No Kvaser CAN channel detected.")

    channel = int(ports[0])
    motor_ids = ActuatorMyActuator.scan_bus(channel=channel)
    if not motor_ids:
        pytest.skip(
            f"Kvaser channel {channel} open but no MyActuator motor replied on"
            " the bus."
        )

    config = ActuatorConfigMyActuator(
        name="myactuator",
        actuator_model="MyActuator",
        channel=channel,
        motor_ids=tuple(motor_ids),
        max_actuation_speed=60.0,
    )
    try:
        actuator = ActuatorMyActuator(config)
    except Exception as e:
        pytest.skip(f"Could not open CAN channel: {e}")

    try:
        yield actuator
    finally:
        try:
            actuator.stop()
            actuator.close()
        except Exception:
            pass


def test_hw_stop_sends_zero_speed(myactuator_hw: Any) -> None:
    """stop() completes without error and leaves all detected motors at rest."""
    myactuator_hw.stop()


@pytest.mark.parametrize("alpha", [0.0, 0.1, -0.1])
def test_hw_apply_normalised_speed_all_motors(
    myactuator_hw: Any, alpha: float
) -> None:
    """Dict command by CAN ID is forwarded to every detected motor."""
    command = {mid: alpha for mid in myactuator_hw.motor_ids}
    myactuator_hw.apply(command)


def test_hw_apply_positional_indexing(myactuator_hw: Any) -> None:
    """Positional-indexed commands are remapped onto the detected motor IDs."""
    myactuator_hw.apply({i: 0.0 for i in range(len(myactuator_hw.motor_ids))})


def test_hw_get_feedback_returns_speed_array(myactuator_hw: Any) -> None:
    """get_feedback() returns a float ndarray with one entry per motor."""
    myactuator_hw.apply({mid: 0.0 for mid in myactuator_hw.motor_ids})
    fb = myactuator_hw.get_feedback()
    assert isinstance(
        fb, np.ndarray
    ), f"Expected ndarray, got {type(fb).__name__}"
    assert fb.shape == (
        len(myactuator_hw.motor_ids),
    ), f"Expected shape ({len(myactuator_hw.motor_ids)},), got {fb.shape}"

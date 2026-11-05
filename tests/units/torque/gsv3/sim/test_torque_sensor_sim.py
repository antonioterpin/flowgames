"""Tests for simulated torque sensor (TorqueSensorSim).

Verifies sinusoid generation, datarate setting, time reset, measurement
type, time-varying output, and avg_torque injection.
"""

import time
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.sim_water_channel.rpc import ChannelStateClient
from flowgames.torque.gsv3.sim.sensor import TorqueSensorSim
from flowgames.torque.torque_sensor import TorqueSensorConfig


@pytest.fixture
def sim_config() -> TorqueSensorConfig:
    """TorqueSensorConfig for simulation."""
    return TorqueSensorConfig.from_config(
        {
            "name": "sim_sensor",
            "sim_config": {
                "sin_freq_hz": 1.0,
                "sin_amplitude": 0.01,
            },
        }
    )


@pytest.fixture
def sim_sensor(sim_config: TorqueSensorConfig) -> TorqueSensorSim:
    """Simulated torque sensor."""
    return TorqueSensorSim(sim_config)


def test_sim_detect_port() -> None:
    """detect_port() returns an empty list in simulation."""
    ports = TorqueSensorSim.detect_port()
    assert ports == [], f"Simulation has no ports to detect, got {ports}"


def test_sim_set_and_get_datarate(
    sim_sensor: TorqueSensorSim,
) -> None:
    """Valid datarates are accepted and returned correctly."""
    sim_sensor.set_datarate(50)
    assert sim_sensor.get_datarate() == "50", (
        "The datarate must round-trip as a string, got"
        f" {sim_sensor.get_datarate()}"
    )


@pytest.mark.parametrize("rate", [0, -10, "fast", None])
def test_sim_set_datarate_invalid(
    sim_sensor: TorqueSensorSim, rate: Any
) -> None:
    """Invalid datarates raise ValueError."""
    with pytest.raises(ValueError, match="Invalid data rate"):
        sim_sensor.set_datarate(rate)


def test_sim_set_zero_resets_time(
    sim_sensor: TorqueSensorSim,
) -> None:
    """set_zero() resets internal time references."""
    sim_sensor.read_measurement()
    time.sleep(0.01)
    sim_sensor.set_zero()
    assert (
        abs(sim_sensor.last_time - sim_sensor.zero_time) < 1e-6
    ), "set_zero() must re-anchor last_time onto zero_time."


def test_sim_read_measurement_type(
    sim_sensor: TorqueSensorSim,
) -> None:
    """read_measurement() returns a float."""
    value = sim_sensor.read_measurement()
    assert isinstance(
        value, float
    ), f"read_measurement must return a float, got {type(value)}"


def test_sim_read_measurement_changes_over_time(
    sim_sensor: TorqueSensorSim,
) -> None:
    """Measurement varies over time due to sine disturbance."""
    sim_sensor.set_datarate(20)
    sim_sensor.set_zero()
    v1 = sim_sensor.read_measurement()
    v2 = sim_sensor.read_measurement()
    v3 = sim_sensor.read_measurement()
    assert not (v1 == v2 == v3), "Measurements did not change over time"


def test_sim_avg_torque_injection(
    sim_sensor: TorqueSensorSim,
) -> None:
    """Injected avg_torque shifts the output."""
    sim_sensor.set_datarate(20)
    sim_sensor.set_zero()

    sim_sensor.avg_torque = 0.1
    values = np.array([sim_sensor.read_measurement() for _ in range(10)])

    assert np.mean(values) > 0.05, "Injected torque not reflected in output"


def test_reset_episode_clears_time_torque_and_channel(
    sim_sensor: TorqueSensorSim,
) -> None:
    """Episode reset restores every simulated sensor state variable."""
    channel = MagicMock(spec=ChannelStateClient)
    sim_sensor._channel_client = channel
    sim_sensor.avg_torque = 1.25
    old_zero = sim_sensor.zero_time

    sim_sensor.reset_episode()

    channel.reset_state.assert_called_once_with()
    assert (
        sim_sensor.avg_torque == 0.0
    ), "Cached torque must not cross episodes."
    assert sim_sensor.zero_time >= old_zero, "The episode clock must restart."
    assert (
        sim_sensor.last_time == sim_sensor.zero_time
    ), "The measurement deadline must restart with the episode clock."

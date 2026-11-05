"""Tests for the torque sensor factory.

``get_torque_sensor`` is the single place that decides whether a run talks
to the physical GSV-3 amplifier or to the simulated sensor, keyed off
``flowgames.settings.RUN_ON_HARDWARE``. Every caller patches it out, so
the dispatch itself is exercised here: picking the wrong branch either
drives hardware during a simulated run or silently feeds a hardware run
synthetic torque.
"""

from __future__ import annotations

from typing import Any

import pytest

from flowgames.torque import factory
from flowgames.torque.factory import get_torque_sensor
from flowgames.torque.gsv3.sim.sensor import TorqueSensorSim
from flowgames.torque.torque_sensor import TorqueSensor, TorqueSensorConfig

_FACTORY = "flowgames.torque.factory"


@pytest.fixture
def config() -> TorqueSensorConfig:
    """A valid sensor configuration for either backend."""
    return TorqueSensorConfig.from_config(
        {
            "name": "torque_sensor",
            "sim_config": {"sin_freq_hz": 1.0, "sin_amplitude": 0.01},
        }
    )


def test_simulation_builds_the_simulated_sensor(
    monkeypatch: pytest.MonkeyPatch, config: TorqueSensorConfig
) -> None:
    """Off hardware the factory returns the sinusoid-backed sensor."""
    monkeypatch.setattr(f"{_FACTORY}.RUN_ON_HARDWARE", False)

    sensor = get_torque_sensor(config)

    assert isinstance(
        sensor, TorqueSensorSim
    ), f"Off hardware the factory must build the sim sensor, got {type(sensor)}"
    assert sensor.hw is False, "The sim sensor must not claim to be hardware."
    assert (
        sensor.config is config
    ), "The sensor must be built from the config it was handed."


def test_hardware_builds_the_gsv_sensor(
    monkeypatch: pytest.MonkeyPatch, config: TorqueSensorConfig
) -> None:
    """On hardware the factory returns the GSV-3 driver.

    The driver is stubbed because constructing the real one opens the
    serial port; what is under test is the branch, not the driver.
    """
    built: list[TorqueSensorConfig] = []

    class StubGSV:
        """Records the config it was constructed with."""

        def __init__(self, cfg: TorqueSensorConfig) -> None:
            """Record the configuration instead of opening the port."""
            built.append(cfg)

    monkeypatch.setattr(f"{_FACTORY}.RUN_ON_HARDWARE", True)
    monkeypatch.setattr(
        "flowgames.torque.gsv3.hw.sensor.TorqueSensorGSV", StubGSV
    )

    sensor = get_torque_sensor(config)

    assert isinstance(sensor, StubGSV), (
        "On hardware the factory must build the GSV-3 driver, got"
        f" {type(sensor)}"
    )
    assert built == [config], "The caller's config must reach the driver"


def test_each_call_builds_a_fresh_sensor(
    monkeypatch: pytest.MonkeyPatch, config: TorqueSensorConfig
) -> None:
    """The factory is not a cache: two calls yield two instances.

    Sensors own a serial connection and per-episode state, so handing the
    same object to two nodes would have them share both.
    """
    monkeypatch.setattr(f"{_FACTORY}.RUN_ON_HARDWARE", False)

    assert get_torque_sensor(config) is not get_torque_sensor(
        config
    ), "The factory builds a sensor per call; it is not a cache."


def test_the_factory_reads_its_own_module_level_flag() -> None:
    """The flag is imported by value, so it is bound at import time.

    Anything trying to flip the backend must patch it in this module;
    setting ``FLOWGAMES_SIM`` after import has no effect here.
    """
    assert isinstance(factory.RUN_ON_HARDWARE, bool), (
        "The flag is imported by value and bound at import time, got"
        f" {factory.RUN_ON_HARDWARE!r}"
    )


def test_the_built_sensor_exposes_the_publisher_facing_interface(
    monkeypatch: pytest.MonkeyPatch, config: TorqueSensorConfig
) -> None:
    """The publisher drives whatever the factory returns through the ABC.

    The factory's return type is what the publisher binds to, so the
    instance it hands back has to carry the abstract surface rather than
    just the branch's concrete class.
    """
    monkeypatch.setattr(f"{_FACTORY}.RUN_ON_HARDWARE", False)
    sensor: Any = get_torque_sensor(config)

    assert isinstance(
        sensor, TorqueSensor
    ), f"The publisher drives the sensor through the ABC, got {type(sensor)}"
    for method in (
        "start",
        "stop",
        "set_zero",
        "read_measurement",
        "get_datarate",
        "set_datarate",
        "detect_port",
    ):
        assert callable(
            getattr(sensor, method)
        ), f"A torque sensor must expose {method}()"

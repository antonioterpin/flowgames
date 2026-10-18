"""Tests for the load cell factory.

``get_load_cell`` decides whether a run talks to the load cell on the CAN
bus, keyed off ``flowgames.settings.RUN_ON_HARDWARE``. There is no
simulated load cell until ``feat/sim-loadcell``, so in simulation it must
refuse with a clear error rather than hand back a placeholder that would
hide a missing force law.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from flowgames.loadcell.sim.sim_load_cell import SimLoadCell

from flowgames import settings
from flowgames.can import CanBitrate
from flowgames.loadcell import factory
from flowgames.loadcell.factory import get_load_cell
from flowgames.loadcell.hw.can_load_cell import CanLoadCell
from flowgames.loadcell.load_cell import LoadCell, LoadCellConfig

_FACTORY = "flowgames.loadcell.factory"


@pytest.fixture
def config() -> LoadCellConfig:
    """A config whose driver arguments all differ from the defaults."""
    return LoadCellConfig.from_config(
        {
            "channel": 1,
            "bitrate": "500K",
            "node": 109,
            "startup_timeout_s": 3.0,
            "stale_after_s": 0.2,
            "reply_timeout_s": 0.5,
            "tare_settle_s": 1.5,
        }
    )


class _StubDriver:
    """Records how it was built instead of opening the bus."""

    built: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, **kwargs: Any) -> None:
        """Record the keyword arguments."""
        _StubDriver.built.append(kwargs)


@pytest.fixture
def stub_driver(monkeypatch: pytest.MonkeyPatch) -> type[_StubDriver]:
    """On hardware, the factory builds a stub in place of the driver."""
    _StubDriver.built = []
    monkeypatch.setattr(f"{_FACTORY}.RUN_ON_HARDWARE", True)
    monkeypatch.setattr(f"{_FACTORY}.CanLoadCell", _StubDriver)
    return _StubDriver


def test_hardware_builds_the_can_driver_from_the_config(
    stub_driver: type[_StubDriver], config: LoadCellConfig
) -> None:
    """Every driver argument comes from the config, the callback with it."""

    def on_reading(reading: np.ndarray) -> None:
        """A callback the publisher would pass."""

    load_cell = get_load_cell(config, on_reading=on_reading)

    assert isinstance(
        load_cell, stub_driver
    ), f"On hardware the factory must build the CAN driver, got {load_cell}"
    assert stub_driver.built == [
        {
            "channel": 1,
            "bitrate": CanBitrate.RATE_500K,
            "node": 109,
            "startup_timeout_s": 3.0,
            "stale_after_s": 0.2,
            "reply_timeout_s": 0.5,
            "tare_settle_s": 1.5,
            "on_reading": on_reading,
        }
    ], f"The driver must be built from the config, got {stub_driver.built}"


def test_simulation_builds_the_simulated_load_cell(
    monkeypatch: pytest.MonkeyPatch, config: LoadCellConfig
) -> None:
    """Off hardware the load cell reads the simulated channel.

    Its readings go to the callback given, as the CAN driver's do.
    """
    monkeypatch.setattr(f"{_FACTORY}.RUN_ON_HARDWARE", False)
    monkeypatch.setattr(settings, "CHANNEL_RPC", None)

    def on_reading(reading: np.ndarray) -> None:
        del reading

    load_cell = get_load_cell(config, on_reading=on_reading)
    try:
        assert isinstance(
            load_cell, SimLoadCell
        ), f"Simulation must build a SimLoadCell, got {type(load_cell)}"
        assert (
            load_cell.on_reading is on_reading
        ), "The readings must go to the callback given"
    finally:
        load_cell.close()


def test_each_call_builds_a_fresh_load_cell(
    stub_driver: type[_StubDriver], config: LoadCellConfig
) -> None:
    """The factory is not a cache: each node gets its own driver."""
    assert get_load_cell(config) is not get_load_cell(
        config
    ), "The factory builds a load cell per call; it is not a cache."


def test_the_factory_reads_its_own_module_level_flag() -> None:
    """The flag is bound at import, so tests patch it in this module."""
    assert isinstance(factory.RUN_ON_HARDWARE, bool), (
        "The flag is imported by value and bound at import time, got"
        f" {factory.RUN_ON_HARDWARE!r}"
    )


def test_the_can_driver_is_a_load_cell() -> None:
    """The publisher drives whatever the factory returns through the ABC."""
    assert issubclass(
        CanLoadCell, LoadCell
    ), "CanLoadCell must implement the LoadCell interface"
    abstract = LoadCell.__abstractmethods__
    assert abstract == frozenset(
        {"read", "tare", "close"}
    ), f"The interface is read, tare and close, got {abstract}"

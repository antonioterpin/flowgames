"""Tests for the simulated load cell, against a real channel server.

In simulation the load cell reads the channel instead of CAN node 108: a
thread pulls the channel's state at the load cell's rate (100 Hz, as the
real one sends) and hands each ``[lift, drag]`` in mN to the publisher,
exactly as the CAN driver's read thread does. These tests pin that it
reads what the law gives and follows it; that it pulls at its rate; that
no forces from the law means no reading, and a reading goes stale when
the law stops giving forces; that a tare changes nothing, since the
simulated cell has no zero drift; that noise has the spread set, and none
by default; that the topic is a setting; that without a channel it reads
zeros, so a run without physics still runs; that a failed pull is
survived; and that closing ends its thread.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Generator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames import settings
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.sim import sim_load_cell
from flowgames.loadcell.sim.sim_load_cell import SimLoadCell
from flowgames.sim_water_channel.rpc import (
    ChannelStateClient,
    ChannelStateServer,
)

_TOPIC = "loadcell"


class _Law:
    """A law giving whatever forces the test sets, under its topic."""

    def __init__(self, topic: str = _TOPIC) -> None:
        """Give [12.5, 3.0] mN until told otherwise."""
        self.topic = topic
        self.value: Any = [12.5, 3.0]

    def __call__(
        self,
        sim_params: dict[str, Any],
        actuators: dict[str, Any],
        sensors: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The forces set, whatever the actuators pushed."""
        return {self.topic: self.value}, state


class _Readings:
    """Every reading handed on, safe to read from the test's thread."""

    def __init__(self) -> None:
        """Start with none."""
        self._lock = threading.Lock()
        self._all: list[np.ndarray] = []

    def __call__(self, reading: np.ndarray) -> None:
        """Keep a reading; called on the load cell's thread."""
        with self._lock:
            self._all.append(np.array(reading, dtype=float))

    @property
    def all(self) -> list[np.ndarray]:
        """Every reading so far."""
        with self._lock:
            return list(self._all)


def _wait_until(
    predicate: Callable[[], bool], what: str, timeout: float = 3.0
) -> None:
    """Poll ``predicate`` until it holds, failing after ``timeout``."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Timed out after {timeout}s waiting for {what}"
            )
        time.sleep(0.005)


def _sim_threads() -> set[threading.Thread]:
    """The simulated load cells' read threads alive now."""
    return {
        thread
        for thread in threading.enumerate()
        if thread.name == "loadcell-sim" and thread.is_alive()
    }


def _run_channel(
    law: _Law, pick_free_port: Callable[[], int]
) -> ChannelStateServer:
    """A channel server running ``law`` at 100 Hz."""
    server = ChannelStateServer(
        update_state_fn=law,
        sim_params={"update_hz": 100.0},
        sensor_topics=[law.topic],
        port=pick_free_port(),
    )
    server.start()
    return server


@pytest.fixture
def law() -> _Law:
    """The channel's law, set by each test."""
    return _Law()


@pytest.fixture
def channel(
    law: _Law,
    pick_free_port: Callable[[], int],
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None]:
    """A channel server running ``law``, which simulated backends couple to."""
    server = _run_channel(law, pick_free_port)
    monkeypatch.setattr(settings, "CHANNEL_RPC", f"127.0.0.1:{server.port}")
    try:
        yield
    finally:
        server.close()


@pytest.fixture
def make_load_cell() -> Generator[Callable[..., tuple[SimLoadCell, _Readings]]]:
    """Factory building simulated load cells, closed in teardown."""
    built: list[SimLoadCell] = []

    def _make(**overrides: Any) -> tuple[SimLoadCell, _Readings]:
        readings = _Readings()
        load_cell = SimLoadCell(
            LoadCellConfig(**overrides), on_reading=readings
        )
        built.append(load_cell)
        return load_cell, readings

    yield _make
    for load_cell in built:
        load_cell.close()


def test_each_reading_is_the_channels_forces(
    channel: None, make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]]
) -> None:
    """The law's [lift, drag] reaches the publisher, and read() gives it."""
    load_cell, readings = make_load_cell()

    _wait_until(lambda: bool(readings.all), "a first reading")

    assert readings.all[0] == pytest.approx(
        [12.5, 3.0]
    ), f"The reading must be the law's forces, got {readings.all[0]}"
    assert load_cell.read() == pytest.approx(
        [12.5, 3.0]
    ), "read() must give the latest reading"


def test_readings_follow_the_channel(
    channel: None,
    law: _Law,
    make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]],
) -> None:
    """When the foil moves, the forces the load cell reads move with it."""
    _, readings = make_load_cell()
    _wait_until(lambda: bool(readings.all), "a first reading")

    law.value = [-4.0, 1.0]

    _wait_until(
        lambda: readings.all[-1].tolist() == [-4.0, 1.0],
        "the reading to follow the law",
    )


def test_it_pulls_at_its_rate(
    channel: None, make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]]
) -> None:
    """About 100 readings a second, as the real load cell sends."""
    _, readings = make_load_cell()
    _wait_until(lambda: bool(readings.all), "a first reading")
    start = len(readings.all)

    time.sleep(0.5)

    count = len(readings.all) - start
    assert (
        20 <= count <= 75
    ), f"About 50 readings in 0.5 s at 100 Hz, got {count}"


def test_no_forces_from_the_law_means_no_reading(
    channel: None,
    law: _Law,
    make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]],
) -> None:
    """A law with no forces yet gives the publisher nothing, not zeros."""
    law.value = None
    load_cell, readings = make_load_cell()

    time.sleep(0.2)

    assert (
        readings.all == []
    ), f"No reading may be handed on, got {readings.all}"
    assert np.isnan(load_cell.read()).all(), "read() must give NaN meanwhile"


def test_the_reading_goes_stale_when_the_law_stops(
    channel: None,
    law: _Law,
    make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]],
) -> None:
    """No forces for stale_after_s: read() gives NaN, as on the hardware."""
    load_cell, readings = make_load_cell(stale_after_s=0.05)
    _wait_until(lambda: bool(readings.all), "a first reading")

    law.value = None

    _wait_until(
        lambda: bool(np.isnan(load_cell.read()).all()),
        "the reading to go stale",
    )


def test_a_tare_changes_nothing(
    channel: None, make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]]
) -> None:
    """The simulated cell has no zero drift, and the setup tares flow-off.

    A tare that subtracted the present forces would cancel the flow's
    drag, which a real tare, with the flow off, never does.
    """
    load_cell, readings = make_load_cell()
    _wait_until(lambda: bool(readings.all), "a first reading")

    started = time.monotonic()
    load_cell.tare()
    took = time.monotonic() - started
    count = len(readings.all)

    assert took < 0.1, f"A simulated tare must return at once, took {took} s"
    _wait_until(lambda: len(readings.all) > count, "a reading after the tare")
    assert readings.all[-1] == pytest.approx(
        [12.5, 3.0]
    ), "A tare must not offset the forces"


def test_noise_has_the_spread_set(
    channel: None, make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]]
) -> None:
    """Gaussian noise of the set standard deviation, per channel."""
    _, readings = make_load_cell(sim_noise_mn=(1.0, 2.0), sim_rate_hz=1000.0)

    _wait_until(lambda: len(readings.all) >= 300, "300 readings", timeout=5.0)

    values = np.array(readings.all[:300])
    lift_std, drag_std = values.std(axis=0, ddof=1)
    assert (
        0.8 < lift_std < 1.2
    ), f"Lift's noise std must be about 1, got {lift_std}"
    assert (
        1.6 < drag_std < 2.4
    ), f"Drag's noise std must be about 2, got {drag_std}"
    assert values.mean(axis=0) == pytest.approx(
        [12.5, 3.0], abs=0.5
    ), "The noise must be centred on the forces"


def test_the_topic_is_a_setting(
    pick_free_port: Callable[[], int],
    monkeypatch: pytest.MonkeyPatch,
    make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]],
) -> None:
    """The load cell reads the topic its law writes."""
    server = _run_channel(_Law(topic="forces"), pick_free_port)
    monkeypatch.setattr(settings, "CHANNEL_RPC", f"127.0.0.1:{server.port}")
    try:
        load_cell, readings = make_load_cell(sim_topic="forces")

        _wait_until(lambda: bool(readings.all), "a reading from 'forces'")
        # Before the server goes, or its thread waits on a dead channel.
        load_cell.close()
    finally:
        server.close()


def test_without_a_channel_it_reads_zeros(
    monkeypatch: pytest.MonkeyPatch,
    make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]],
) -> None:
    """A run with no simulated physics still gets readings: no force."""
    monkeypatch.setattr(settings, "CHANNEL_RPC", None)

    _, readings = make_load_cell()

    _wait_until(lambda: bool(readings.all), "a first reading")
    assert readings.all[0].tolist() == [
        0.0,
        0.0,
    ], f"Without a channel there is no force, got {readings.all[0]}"


def test_a_failed_pull_is_survived(
    channel: None,
    monkeypatch: pytest.MonkeyPatch,
    make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]],
) -> None:
    """An RPC error is logged and loses one reading, not the load cell."""
    recorder = MagicMock()
    monkeypatch.setattr(sim_load_cell, "logger", recorder)
    real_get_state = ChannelStateClient.get_state
    failures = [RuntimeError("the channel did not answer")]

    def flaky_get_state(self: ChannelStateClient) -> dict[str, Any]:
        if failures:
            raise failures.pop()
        return real_get_state(self)

    monkeypatch.setattr(ChannelStateClient, "get_state", flaky_get_state)

    _, readings = make_load_cell()

    _wait_until(lambda: bool(readings.all), "a reading after the failure")
    assert failures == [], "The first pull must have failed"
    assert "the channel did not answer" in str(
        recorder.warning.call_args_list
    ), "The failure must be logged"


def test_close_ends_the_thread_and_can_be_repeated(
    channel: None, make_load_cell: Callable[..., tuple[SimLoadCell, _Readings]]
) -> None:
    """Closing stops the pulls; a second close does nothing."""
    earlier = _sim_threads()
    load_cell, readings = make_load_cell()
    _wait_until(lambda: bool(readings.all), "a first reading")

    load_cell.close()
    load_cell.close()
    count = len(readings.all)
    time.sleep(0.1)

    assert (
        _sim_threads() - earlier == set()
    ), "Closing must end the load cell's thread"
    assert len(readings.all) == count, "No reading may come after closing"
    assert all(
        math.isnan(value) for value in load_cell.read()
    ), "A closed load cell reads NaN"

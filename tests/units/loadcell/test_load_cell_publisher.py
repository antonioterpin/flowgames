"""Tests for LoadCellPublisher, the load cell node (no TinyROS runtime).

The node turns the driver's readings into the one value a run publishes:
the latest good filtered ``[lift, drag]``, never NaN, held between
readings. It checks the run's health on every publish (a driver fault, or
no good reading for ``max_hold_s`` outside a tare), and it tares so that
the next episode can only start on the new zero: publishing paused, the
driver tared, the filter reset, the first good reading published, then
``ready()``.

A stand-in load cell replaces the driver: the test hands the node
readings through the same callback the driver would call.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
from tinyros import TinyNetworkConfig

from flowgames.can import CanBusBusyError
from flowgames.environment.types import FlowGamesCmd
from flowgames.loadcell.load_cell import (
    LoadCell,
    LoadCellConfig,
    ReadingCallback,
)
from flowgames.loadcell.publisher import LoadCellPublisher

_PUBLISHER = "flowgames.loadcell.publisher"
_TOPIC = "loadcell.forces"
# A hold short enough for the silence tests to wait it out.
_SHORT_HOLD_S = 0.05


class StandInLoadCell(LoadCell):
    """A load cell a test drives by hand, through the node's callback.

    Like the real driver, it hands on a first reading while it is being
    built, and after a tare it hands on its post-tare readings a moment
    after ``tare()`` returns, from another thread.
    """

    def __init__(self, on_reading: ReadingCallback | None) -> None:
        """Hand on the first reading, as the driver does at startup."""
        assert on_reading is not None, "The node must pass a reading callback"
        self._on_reading = on_reading
        self.tares = 0
        self.closes = 0
        self.fault: str | None = None
        self.tare_error: Exception | None = None
        self.after_tare: list[tuple[float, float]] = [(3.0, 4.0)]
        self.tare_gate: threading.Event | None = None
        self.tare_started = threading.Event()
        self.hand(0.5, 0.5)

    def hand(self, lift_mn: float, drag_mn: float) -> None:
        """Hand the node one reading, as the driver's read thread would."""
        self._on_reading(np.array([lift_mn, drag_mn]))

    def read(self) -> np.ndarray:
        """Raise a latched fault, as the driver does; otherwise a reading."""
        if self.fault is not None:
            raise RuntimeError(f"Load cell fault: {self.fault}")
        return np.array([0.0, 0.0])

    def tare(self) -> None:
        """Tare, waiting on the gate if a test holds it."""
        self.tare_started.set()
        if self.tare_gate is not None:
            self.tare_gate.wait(2.0)
        if self.tare_error is not None:
            raise self.tare_error
        self.tares += 1
        readings = list(self.after_tare)
        threading.Timer(
            0.02, lambda: [self.hand(*reading) for reading in readings]
        ).start()

    def close(self) -> None:
        """Count the closes."""
        self.closes += 1


@pytest.fixture
def make_publisher(
    empty_network_config: TinyNetworkConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., tuple[LoadCellPublisher, StandInLoadCell, MagicMock]]:
    """Build a node around a stand-in load cell, node runtime bypassed.

    Returns the node, its stand-in load cell, and one mock recording, in
    order, what the node publishes and whether it signals ready or fatal.
    """
    monkeypatch.setattr(f"{_PUBLISHER}.log_value", MagicMock())

    def _make(
        **overrides: Any,
    ) -> tuple[LoadCellPublisher, StandInLoadCell, MagicMock]:
        config = LoadCellConfig.from_config({"name": "load_cell", **overrides})
        built: list[StandInLoadCell] = []

        def _get_load_cell(
            _config: LoadCellConfig, on_reading: ReadingCallback | None = None
        ) -> StandInLoadCell:
            built.append(StandInLoadCell(on_reading))
            return built[-1]

        with (
            patch(f"{_PUBLISHER}.ComponentNode.__init__", return_value=None),
            patch(f"{_PUBLISHER}.get_load_cell", side_effect=_get_load_cell),
        ):
            node = LoadCellPublisher(config, empty_network_config, topic=_TOPIC)
        events = MagicMock()
        node.name = "load_cell"
        node.publish = events.publish  # type: ignore[method-assign]
        node.ready = events.ready  # type: ignore[method-assign]
        node.fatal = events.fatal  # type: ignore[method-assign]
        return node, built[0], events

    return _make


def _with_average(window: int) -> dict[str, Any]:
    """Config overrides for an average over ``window`` readings."""
    return {
        "filter_configs": [
            {"type": "AverageFilter", "parameters": {"window_size": window}}
        ]
    }


# --------------------------------------------------------------------- #
# Opening
# --------------------------------------------------------------------- #
def test_a_load_cell_that_will_not_open_signals_fatal_with_the_reason(
    empty_network_config: TinyNetworkConfig,
) -> None:
    """The run ends at once, saying why, rather than at a startup timeout.

    An operator tool left open is the likeliest cause. The node signals
    fatal and terminated itself, since the launcher gets no node to signal
    on, then re-raises.
    """
    config = LoadCellConfig.from_config({"name": "load_cell"})
    fatal = MagicMock()
    terminated = MagicMock()
    refusal = CanBusBusyError("An operator tool is using CAN channel 0.")

    with (
        patch(f"{_PUBLISHER}.ComponentNode.__init__", return_value=None),
        patch(f"{_PUBLISHER}.get_load_cell", side_effect=refusal),
        patch.object(LoadCellPublisher, "fatal", fatal),
        patch.object(LoadCellPublisher, "terminated", terminated),
        pytest.raises(CanBusBusyError),
    ):
        LoadCellPublisher(config, empty_network_config, topic=_TOPIC)

    assert fatal.call_args == call(
        "Load cell could not start: An operator tool is using CAN channel 0."
    ), f"fatal must carry the reason, got {fatal.call_args}"
    terminated.assert_called_once()


# --------------------------------------------------------------------- #
# Readings
# --------------------------------------------------------------------- #
def test_a_good_reading_becomes_the_latest_value(
    make_publisher: Callable[..., Any],
) -> None:
    """With no filter, the latest good reading is published unchanged."""
    node, load_cell, _ = make_publisher()

    load_cell.hand(1.0, -2.0)

    assert node.get_forces() == pytest.approx(
        [1.0, -2.0]
    ), "The latest good reading must be the value published"


def test_good_readings_go_through_the_filter(
    make_publisher: Callable[..., Any],
) -> None:
    """The YAML's filter chain shapes the published value."""
    node, load_cell, _ = make_publisher(**_with_average(2))

    load_cell.hand(2.0, 4.0)
    load_cell.hand(4.0, 8.0)

    assert node.get_forces() == pytest.approx(
        [3.0, 6.0]
    ), "Two readings averaged over a window of 2"


def test_a_reading_with_a_nan_is_skipped_and_the_last_value_held(
    make_publisher: Callable[..., Any],
) -> None:
    """A NaN neither reaches the filter nor the environment.

    One NaN inside an average would make that channel NaN for a whole
    window, and an agent fed NaN can ruin its training.
    """
    node, load_cell, _ = make_publisher(**_with_average(2))
    load_cell.hand(2.0, 4.0)

    load_cell.hand(math.nan, 9.0)
    held = node.get_forces()
    load_cell.hand(4.0, 8.0)

    assert held == pytest.approx(
        [1.25, 2.25]
    ), f"A NaN reading must leave the last good value in place, got {held}"
    assert node.get_forces() == pytest.approx(
        [3.0, 6.0]
    ), "The NaN reading must never have entered the filter"


def test_there_is_no_value_before_the_first_good_reading(
    make_publisher: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node that has only seen NaN has nothing to publish yet."""
    monkeypatch.setattr(StandInLoadCell, "hand", _first_hand_is_nan)
    node, _, _ = make_publisher()

    with pytest.raises(RuntimeError, match="no good reading yet"):
        node.get_forces()


def _first_hand_is_nan(self: StandInLoadCell, lift: float, drag: float) -> None:
    """Replace the stand-in's startup reading with a NaN one."""
    self._on_reading(np.array([math.nan, math.nan]))


# --------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------- #
def test_health_is_good_while_readings_arrive(
    make_publisher: Callable[..., Any],
) -> None:
    """Fresh good readings and no driver fault: nothing to report."""
    node, load_cell, _ = make_publisher()
    load_cell.hand(1.0, 1.0)

    node.check_health()  # raises if the run should end


def test_a_driver_fault_ends_the_run(
    make_publisher: Callable[..., Any],
) -> None:
    """The driver's watchdog fault is surfaced, with its message.

    Readings keep coming after a fault, so the node asks the driver.
    """
    node, load_cell, _ = make_publisher()
    load_cell.fault = "Another sender sent _T_ to load cell node 108"

    with pytest.raises(RuntimeError, match="Another sender sent _T_"):
        node.check_health()


def test_silence_beyond_max_hold_ends_the_run(
    make_publisher: Callable[..., Any],
) -> None:
    """No good reading for max_hold_s: the held value is no longer true."""
    node, _, _ = make_publisher(max_hold_s=_SHORT_HOLD_S)

    time.sleep(2 * _SHORT_HOLD_S)

    with pytest.raises(RuntimeError, match="no good reading for"):
        node.check_health()


def test_silence_during_a_tare_is_not_a_fault(
    make_publisher: Callable[..., Any],
) -> None:
    """A tare takes longer than the hold; that silence is expected."""
    node, load_cell, _ = make_publisher(max_hold_s=_SHORT_HOLD_S)
    load_cell.tare_gate = threading.Event()
    tare = threading.Thread(target=node.tare)
    tare.start()
    assert load_cell.tare_started.wait(2.0), "The node must start the tare"

    time.sleep(2 * _SHORT_HOLD_S)
    node.check_health()  # raises if the tare's silence counted
    load_cell.tare_gate.set()
    tare.join(timeout=2.0)

    assert not tare.is_alive(), "The tare must finish once released"


# --------------------------------------------------------------------- #
# Tare
# --------------------------------------------------------------------- #
def test_the_tare_command_publishes_the_new_zero_before_ready(
    make_publisher: Callable[..., Any],
) -> None:
    """The next episode can only start on a value taken after the tare.

    The filter is reset, so the old zero's readings do not average into
    the new value, which is published before ready().
    """
    node, load_cell, events = make_publisher(**_with_average(3))
    load_cell.hand(10.0, 10.0)
    load_cell.after_tare = [(1.0, 2.0)]

    node.on_cmd(FlowGamesCmd(command="tare", data={}).to_dict())

    assert load_cell.tares == 1, "The node must tare the load cell"
    names = [name for name, _, _ in events.mock_calls]
    assert names == [
        "publish",
        "ready",
    ], f"Publish the new zero, then ready(); got {events.mock_calls}"
    topic, value = events.publish.call_args.args
    assert topic == _TOPIC, f"The value must go to {_TOPIC}, got {topic}"
    assert value == pytest.approx(
        [1.0, 2.0]
    ), f"The first post-tare reading, unaveraged with the old, got {value}"


def test_a_node_that_only_logs_still_tares_and_answers(
    make_publisher: Callable[..., Any],
) -> None:
    """With no topic there is nothing to publish, but the tare still runs."""
    node, load_cell, events = make_publisher()
    node.topic = None

    node.on_cmd(FlowGamesCmd(command="tare", data={}).to_dict())

    assert load_cell.tares == 1, "The node must still tare the load cell"
    events.publish.assert_not_called()
    events.ready.assert_called_once()


def test_publishing_pauses_during_a_tare(
    make_publisher: Callable[..., Any],
) -> None:
    """The launcher publishes nothing while the zero is moving."""
    node, load_cell, _ = make_publisher()
    load_cell.tare_gate = threading.Event()
    tare = threading.Thread(target=node.tare)
    tare.start()
    assert load_cell.tare_started.wait(2.0), "The node must start the tare"

    during = node.is_taring
    load_cell.tare_gate.set()
    tare.join(timeout=2.0)

    assert during, "is_taring must be true while the load cell tares"
    assert not node.is_taring, "is_taring must be false once the tare is done"


def test_a_failing_tare_signals_fatal_not_ready(
    make_publisher: Callable[..., Any],
) -> None:
    """A refused tare leaves the zero unknown: the run must end."""
    node, load_cell, events = make_publisher()
    load_cell.tare_error = RuntimeError("refused the tare (Nack)")

    node.on_cmd(FlowGamesCmd(command="tare", data={}).to_dict())

    events.ready.assert_not_called()
    assert events.fatal.call_args == call(
        "Load cell tare failed: refused the tare (Nack)"
    ), f"The failure must be reported as fatal, got {events.fatal.call_args}"


def test_no_good_reading_after_a_tare_signals_fatal(
    make_publisher: Callable[..., Any],
) -> None:
    """A tare with nothing after it cannot give the next episode a zero.

    The node waits for that first reading as long as for the first one at
    startup, ``startup_timeout_s``.
    """
    node, load_cell, events = make_publisher(startup_timeout_s=_SHORT_HOLD_S)
    load_cell.after_tare = []

    node.on_cmd(FlowGamesCmd(command="tare", data={}).to_dict())

    events.ready.assert_not_called()
    events.fatal.assert_called_once()
    assert "no good reading" in events.fatal.call_args.args[0], (
        "The fatal message must say no reading came after the tare, got"
        f" {events.fatal.call_args}"
    )


def test_startup_tares_by_default(make_publisher: Callable[..., Any]) -> None:
    """At startup the node tares, and has the new zero's value after."""
    node, load_cell, _ = make_publisher()

    node.startup()

    assert load_cell.tares == 1, "The node must tare at startup"
    assert node.get_forces() == pytest.approx(
        [3.0, 4.0]
    ), "After the startup tare, the value is the first post-tare reading"


def test_startup_can_skip_the_tare(make_publisher: Callable[..., Any]) -> None:
    """With the flow already running, a startup tare would zero its drag."""
    node, load_cell, _ = make_publisher(tare_at_startup=False)

    node.startup()

    assert load_cell.tares == 0, "tare_at_startup false must skip the tare"
    assert node.get_forces() == pytest.approx(
        [0.5, 0.5]
    ), "Without a tare, the value is the first good reading"


def test_an_unknown_command_is_refused(
    make_publisher: Callable[..., Any],
) -> None:
    """Only tare, besides the lifecycle commands, is the node's to answer."""
    node, _, _ = make_publisher()

    with pytest.raises(ValueError, match="tare"):
        node.on_cmd(FlowGamesCmd(command="set_zero", data={}).to_dict())


# --------------------------------------------------------------------- #
# Stop
# --------------------------------------------------------------------- #
def test_stop_closes_the_load_cell_once(
    make_publisher: Callable[..., Any],
) -> None:
    """stop() releases the bus; a second stop() does nothing."""
    node, load_cell, _ = make_publisher()

    node.stop()
    node.stop()

    assert load_cell.closes == 1, "stop() must close the load cell once"
    assert node.is_stopping, "stop() must mark the node stopping"


def test_stop_survives_a_load_cell_that_will_not_close(
    make_publisher: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing close is logged; the node still stops."""
    node, load_cell, _ = make_publisher()

    def _refuse() -> None:
        raise RuntimeError("canERR_INVHANDLE")

    monkeypatch.setattr(load_cell, "close", _refuse)

    node.stop()

    assert node.is_stopping, "stop() must mark the node stopping anyway"


@pytest.mark.parametrize("enabled", [True, False])
def test_raw_readings_use_episode_logging_before_filtering(
    make_publisher: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    """Record each force pair through the standard episode logger."""
    node, load_cell, _ = make_publisher(**_with_average(2))
    node.log_forces = enabled
    logged = MagicMock()
    monkeypatch.setattr(f"{_PUBLISHER}.log_value", logged)
    for pair in [(1.0, 2.0), (math.nan, math.nan), (3.0, 4.0)]:
        load_cell.hand(*pair)
    assert logged.call_count == (3 if enabled else 0), "Honor log_forces"
    if enabled:
        np.testing.assert_allclose(
            [call.args[0] for call in logged.call_args_list],
            [[1.0, 2.0], [math.nan, math.nan], [3.0, 4.0]],
            equal_nan=True,
        )
        assert all(
            {key: call.kwargs[key] for key in ("prefix", "logger_type")}
            == {
                "prefix": "load_cell/raw_forces_mn",
                "logger_type": "episodic",
            }
            for call in logged.call_args_list
        ), "Use the node's episode scope"
    np.testing.assert_allclose(node.get_forces(), [2.0, 3.0])
    node.stop()

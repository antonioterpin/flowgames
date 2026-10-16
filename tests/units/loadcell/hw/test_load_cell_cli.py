"""Tests for the load cell's operator tool, on a fake node 108.

``python -m flowgames.loadcell.hw.cli <command>`` is for the jobs that need
a person at the setup, never during a run. It opens the node through the
run's driver with the operator lock, so it is refused while a run uses the
bus, and every failure (a busy bus, a silent node, a refusal) ends it with
one line saying why and exit code 1. These tests cover the tool and its
simple commands: ``tare``, ``signs``, ``params`` and ``watch``.

The tool talks through a console; a scripted one stands in for the
terminal, recording what is said and answering what is asked.
"""

from __future__ import annotations

import math
import runpy
import sys
from collections.abc import Callable, Sequence

import pytest

from flowgames.can import CanBusLock
from flowgames.loadcell.hw.cli import cli as cli_module
from flowgames.loadcell.hw.cli import commands
from flowgames.loadcell.hw.protocol import (
    CalibrationStage,
    LoadCellReply,
)
from tests.support.fake_canlib import FakeCanlib, patch_canlib
from tests.support.fake_load_cell import FakeLoadCellBus

_DRIVER = "flowgames.loadcell.hw.can_load_cell"


class ScriptedConsole:
    """A terminal stand-in: records what is said, answers what is asked."""

    def __init__(
        self,
        answers: Sequence[str] = (),
        on_say: Callable[[str], None] | None = None,
    ) -> None:
        """Answer each question with the next scripted answer, in order."""
        self.lines: list[str] = []
        self._answers = list(answers)
        self._on_say = on_say

    def say(self, text: str) -> None:
        """Record a line, and let the test react to it."""
        self.lines.append(text)
        if self._on_say is not None:
            self._on_say(text)

    def ask(self, prompt: str) -> str:
        """Record the prompt and give the next answer."""
        self.lines.append(prompt)
        return self._answers.pop(0)

    @property
    def text(self) -> str:
        """Everything said and asked, one line each."""
        return "\n".join(self.lines)


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch) -> FakeLoadCellBus:
    """A fake node 108 on a fake Kvaser channel, wired into the driver."""
    bus = FakeLoadCellBus()
    patch_canlib(monkeypatch, FakeCanlib(bus), module=_DRIVER)
    monkeypatch.setattr(cli_module, "attach_console", lambda *_a, **_k: None)
    monkeypatch.setattr(cli_module.gg, "finish", lambda: None)
    return bus


def _run(argv: list[str], console: ScriptedConsole | None = None) -> int:
    """Run the tool as ``python -m flowgames.loadcell.hw.cli`` would."""
    return cli_module.main(argv, console=console or ScriptedConsole())


# --------------------------------------------------------------------- #
# The tool
# --------------------------------------------------------------------- #
def test_a_busy_bus_ends_with_one_line_saying_why(
    node: FakeLoadCellBus,
) -> None:
    """During a run the tool is refused, sends nothing, and says so."""
    console = ScriptedConsole()

    with CanBusLock(0, "run"):
        code = _run(["params"], console)

    assert code == 1, f"A busy bus must exit with code 1, got {code}"
    assert (
        "A FlowGames run is using CAN channel 0" in console.text
    ), f"The refusal must be said, got {console.text!r}"
    assert node.writes == [], "A refused tool must send nothing"


def test_a_silent_node_ends_with_one_line_saying_why(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong address, no power or a wrong bitrate is named, not hung on."""
    monkeypatch.setattr(cli_module, "_STARTUP_TIMEOUT_S", 0.1)
    node.streams = False
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 1, f"A silent node must exit with code 1, got {code}"
    assert (
        "No telemetry from load cell node 108" in console.text
    ), f"The tool must say the node is silent, got {console.text!r}"


def test_the_tool_opens_the_node_it_is_told(node: FakeLoadCellBus) -> None:
    """A new node answers at the factory address, 1, until commissioned."""
    node.node = 1
    console = ScriptedConsole()

    code = _run(["--node", "1", "params"], console)

    assert code == 0, f"Node 1 must be reachable with --node 1, got {code}"
    assert "0x01" in console.text, f"Node 1's address, got {console.text!r}"


def test_the_tool_runs_as_a_module(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``python -m flowgames.loadcell.hw.cli`` reaches the same entry point."""
    monkeypatch.setattr(sys, "argv", ["cli", "--help"])

    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("flowgames.loadcell.hw.cli", run_name="__main__")

    assert stopped.value.code == 0, "--help exits 0"


def test_the_terminal_prints_and_reads_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """At the setup, the tool talks on the terminal and reads typed lines."""
    monkeypatch.setattr(
        "builtins.input", lambda prompt: f"typed after {prompt}"
    )
    terminal = commands.Terminal()

    terminal.say("hello")
    answer = terminal.ask("prompt> ")

    assert capsys.readouterr().out == "hello\n", "say() prints one line"
    assert answer == "typed after prompt> ", "ask() returns the typed line"


def test_the_tool_releases_the_bus_when_done(node: FakeLoadCellBus) -> None:
    """Once the tool exits, a run may start."""
    _run(["params"])

    assert node.close_calls == 1, "The tool must close the channel"
    with CanBusLock(0, "run") as run:
        assert run.held, "The tool must release the operator lock"


# --------------------------------------------------------------------- #
# tare
# --------------------------------------------------------------------- #
def test_tare_tares_and_says_so(node: FakeLoadCellBus) -> None:
    """One _T_, its Ack, and a line saying the zero is set."""
    console = ScriptedConsole()

    code = _run(["tare"], console)

    assert code == 0, f"An acknowledged tare exits 0, got {code}"
    assert node.commands == [b"_T_"], f"Only _T_ is sent, got {node.commands}"
    assert "Tared" in console.text, f"The tare must be reported: {console.text}"


def test_a_refused_tare_ends_with_an_error(node: FakeLoadCellBus) -> None:
    """Nack: a calibration is running, or a cell timed out."""
    node.tare_reply = LoadCellReply.NACK
    console = ScriptedConsole()

    code = _run(["tare"], console)

    assert code == 1, f"A refused tare exits 1, got {code}"
    assert "refused the tare (Nack)" in console.text, console.text


# --------------------------------------------------------------------- #
# signs
# --------------------------------------------------------------------- #
def test_signs_alone_only_shows_them(node: FakeLoadCellBus) -> None:
    """Without --lift or --drag nothing is changed."""
    node.negate_drag = True
    console = ScriptedConsole()

    code = _run(["signs"], console)

    assert code == 0, f"Showing the signs exits 0, got {code}"
    assert (
        "lift normal, drag negated" in console.text
    ), f"The signs must be shown, got {console.text!r}"
    assert node.commands == [b"_PARAM_"], f"Only read, got {node.commands}"


def test_signs_sets_only_what_is_asked_and_shows_the_result(
    node: FakeLoadCellBus,
) -> None:
    """A changed sign is sent, saved on the node, and read back."""
    console = ScriptedConsole()

    code = _run(["signs", "--drag", "negated"], console)

    assert code == 0, f"An accepted sign change exits 0, got {code}"
    assert b"_DN_\x01" in node.commands, f"Sent {node.commands}"
    assert not any(
        c.startswith(b"_LN_") for c in node.commands
    ), "Lift's sign was not asked to change"
    assert node.negate_drag, "The node must now negate drag"
    assert (
        "lift normal, drag negated" in console.lines[-1]
    ), f"The new signs must be read back last, got {console.lines}"


def test_a_refused_sign_change_ends_with_an_error(
    node: FakeLoadCellBus,
) -> None:
    """The node refuses during a calibration: say so, change nothing."""
    node.calibration_stage = CalibrationStage.PROMPT_LIFT
    console = ScriptedConsole()

    code = _run(["signs", "--lift", "negated"], console)

    assert code == 1, f"A refused change exits 1, got {code}"
    assert "_E1_" in console.text, f"The refusal must be said: {console.text}"
    assert not node.negate_lift, "Nothing may have changed"


# --------------------------------------------------------------------- #
# params
# --------------------------------------------------------------------- #
def test_params_prints_every_setting_decoded(node: FakeLoadCellBus) -> None:
    """Hex address, bitrate by name, the matrix in numbers, the signs."""
    node.negate_lift = True
    node.cal_mass_milli = 112340
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 0, f"Reading the settings exits 0, got {code}"
    for expected in (
        "0x6C (108)",
        "1M",
        "[[1.002, -0.031], [0.004, 0.998]]",
        "lift negated, drag normal",
        "112.34 g",
    ):
        assert expected in console.text, f"Missing {expected!r}: {console.text}"


def test_a_partial_dump_shows_what_it_has_and_what_it_does_not_know() -> None:
    """A setting the tool does not know is shown as the node sent it."""
    lines = commands.describe_parameters(
        {"can_addr": "0x6C", "can_bitrate": "7", "future_key": "42"}
    )

    assert lines == [
        "CAN address:    0x6C (108)",
        "CAN bitrate:    code 7",
        "future_key: 42",
    ], f"Only what the dump has, unknown keys raw, got {lines}"


def test_params_of_a_node_never_calibrated(node: FakeLoadCellBus) -> None:
    """A proof mass of 0 means no calibration was ever saved."""
    console = ScriptedConsole()

    _run(["params"], console)

    assert "never calibrated" in console.text, console.text


# --------------------------------------------------------------------- #
# watch
# --------------------------------------------------------------------- #
def _sends_when_watching(
    node: FakeLoadCellBus, readings: list[tuple[float, float]]
) -> Callable[[str], None]:
    """Have the node send ``readings`` as soon as the tool starts watching."""

    def _on_say(text: str) -> None:
        if text.startswith("Watching"):
            for lift, drag in readings:
                node.send_reading(lift, drag)

    return _on_say


def test_watch_reports_each_channels_mean_and_spread(
    node: FakeLoadCellBus,
) -> None:
    """For the setup checks: a known mass's sign, the noise at rest."""
    console = ScriptedConsole(
        on_say=_sends_when_watching(node, [(10, 1), (12, 1), (14, 1)])
    )

    code = _run(["watch", "--seconds", "0.5"], console)

    assert code == 0, f"Watching exits 0, got {code}"
    assert "3 readings" in console.text, console.text
    assert (
        "lift: mean 12.000 mN, std 2.000 mN" in console.text
    ), f"Lift's mean and sample std, got {console.text!r}"
    assert "drag: mean 1.000 mN, std 0.000 mN" in console.text, console.text


def test_watch_leaves_a_stale_channel_out_of_its_numbers(
    node: FakeLoadCellBus,
) -> None:
    """A NaN from the node is counted out, not averaged in."""
    console = ScriptedConsole(
        on_say=_sends_when_watching(node, [(10, 1), (math.nan, 1), (14, 1)])
    )

    _run(["watch", "--seconds", "0.5"], console)

    assert "lift: mean 12.000 mN" in console.text, console.text
    assert "1 lift reading was stale" in console.text, console.text


def test_watch_says_when_a_channel_was_stale_throughout(
    node: FakeLoadCellBus,
) -> None:
    """A channel with no good reading has no numbers, only a warning."""
    console = ScriptedConsole(
        on_say=_sends_when_watching(node, [(1, math.nan), (2, math.nan)])
    )

    _run(["watch", "--seconds", "0.5"], console)

    assert "drag: every reading was stale" in console.text, console.text


def test_watch_shows_the_latest_reading_as_it_goes(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While it collects, the tool shows where the forces are."""
    monkeypatch.setattr(commands, "_WATCH_REPORT_PERIOD_S", 0.1)
    console = ScriptedConsole(on_say=_sends_when_watching(node, [(5, -2)]))

    _run(["watch", "--seconds", "0.5"], console)

    assert (
        "  lift 5.0 mN, drag -2.0 mN" in console.lines
    ), f"The latest reading must be shown as it goes, got {console.lines}"


def test_watch_with_nothing_to_watch_ends_with_an_error(
    node: FakeLoadCellBus,
) -> None:
    """No reading in the window is a node gone quiet, not a zero."""
    console = ScriptedConsole()

    code = _run(["watch", "--seconds", "0.2"], console)

    assert code == 1, f"No reading must exit 1, got {code}"
    assert "No reading" in console.text, console.text


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "ten"])
def test_watch_needs_a_positive_duration(
    node: FakeLoadCellBus, seconds: str
) -> None:
    """A watch of no time is a usage error, before the bus is opened."""
    with pytest.raises(SystemExit) as stopped:
        _run(["watch", "--seconds", seconds])

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"
    assert node.writes == [], "Nothing may reach the bus"

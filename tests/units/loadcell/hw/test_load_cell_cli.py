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
import struct
import sys
from collections.abc import Callable, Sequence

import pytest

from flowgames.can import CanBusLock
from flowgames.loadcell.hw.cli import cli as cli_module
from flowgames.loadcell.hw.cli import commands
from flowgames.loadcell.hw.protocol import (
    CalibrationError,
    CalibrationStage,
    LoadCellReply,
)
from tests.support import fake_load_cell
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
    """Hex address, bitrate by name, the matrix as sent, the signs.

    The node sends the inverse matrix in grams per ADC count x1000,
    truncated to whole numbers, so it is shown as sent and labelled: on
    the setup its entries are too small to survive (all 0).
    """
    node.negate_lift = True
    node.cal_mass_milli = 112340
    node.inverse_milli = (1, 0, -2, 3)
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 0, f"Reading the settings exits 0, got {code}"
    for expected in (
        "0x6C (108)",
        "1M",
        "Inverse matrix: [[1, 0], [-2, 3]] (x1000 g per ADC count, "
        "truncated by the node)",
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


def test_params_asks_again_when_frames_are_lost(node: FakeLoadCellBus) -> None:
    """On the setup a dump lost three frames; the tool asks again."""
    node.garbled_dumps = 1
    node.negate_lift = True
    node.negate_drag = True
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 0, f"A retried dump exits 0, got {code}"
    assert (
        "Signs:          lift negated, drag negated" in console.lines
    ), f"The complete dump must be shown, got {console.lines}"


def test_ctrl_c_ends_a_command_with_one_line(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No traceback: one line, exit code 1, the bus released."""

    def _interrupt(self: object) -> dict[str, str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "flowgames.loadcell.hw.can_load_cell.CanLoadCell.read_parameters",
        _interrupt,
    )
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 1, f"An interrupted command exits 1, got {code}"
    assert console.lines[-1] == "Interrupted.", console.lines
    assert node.close_calls == 1, "The bus must still be released"


def test_ctrl_c_while_opening_the_node_ends_with_one_line(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupting the wait for the node's first reading: one line too."""

    def _interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "CanLoadCell", _interrupt)
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 1, f"An interrupted start exits 1, got {code}"
    assert console.lines == ["Interrupted."], console.lines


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


def test_ctrl_c_during_watch_gives_the_summary_so_far(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopping a long watch early still gives its numbers."""

    def _send_and_wait(text: str) -> None:
        if text.startswith("Watching"):
            for lift, drag in [(10, 1), (12, 1), (14, 1)]:
                node.send_reading(lift, drag)
            node.wait_all_handled()

    def _interrupt(seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(commands.time, "sleep", _interrupt)
    console = ScriptedConsole(on_say=_send_and_wait)

    code = _run(["watch", "--seconds", "60"], console)

    assert code == 0, f"A watch stopped early still exits 0, got {code}"
    assert any(
        line.startswith("Stopped early after") for line in console.lines
    ), console.lines
    assert "lift: mean 12.000 mN, std 2.000 mN" in console.text, console.text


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


# --------------------------------------------------------------------- #
# calibrate
# --------------------------------------------------------------------- #
_LD_50G = b"_LD_" + struct.pack("<f", 50.0)


def test_a_calibration_runs_every_stage_and_shows_the_new_matrix(
    node: FakeLoadCellBus,
) -> None:
    """Three Enters, ten stages, then the matrix the node now applies."""
    console = ScriptedConsole(answers=["", "", ""])

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 0, f"A completed calibration exits 0, got {code}"
    assert node.commands == [
        _LD_50G,
        b"_LDA_",
        b"_LDA_",
        b"_LDA_",
        b"_PARAM_",
    ], f"_LD_, one _LDA_ per prompt, then a read-back; got {node.commands}"
    for line in (
        "[1/10] Taring both channels for the lift axis...",
        "[2/10] Hang the proof mass on the LIFT pulley, then confirm.",
        "[4/10] Remove the mass from the LIFT pulley, then confirm.",
        "[6/10] Hang the proof mass on the DRAG pulley, then confirm.",
        "[10/10] Calibration complete -- S^-1 is live.",
    ):
        assert line in console.lines, f"Missing {line!r}: {console.lines}"
    assert (
        "New inverse matrix: [[0, 0], [0, 0]] (x1000 g per ADC count, "
        "truncated by the node), proof mass 50 g." in console.lines
    ), f"The new matrix must be read back, got {console.lines}"


def test_each_prompt_shows_the_live_reading(node: FakeLoadCellBus) -> None:
    """Whether the mass really hangs is visible before confirming it."""

    def _hang_the_mass(text: str) -> None:
        if "Hang the proof mass on the LIFT" in text:
            node.send_reading(1101.9, 12.0)
            node.wait_all_handled()

    console = ScriptedConsole(answers=["", "", ""], on_say=_hang_the_mass)

    _run(["calibrate", "--proof-mass", "50"], console)

    assert (
        "       now: lift 1101.9 mN, drag 12.0 mN" in console.lines
    ), f"The prompt must show the live reading, got {console.lines}"


def test_r_shows_the_reading_again_without_confirming(
    node: FakeLoadCellBus,
) -> None:
    """Refreshing the reading never moves the sequence on."""
    console = ScriptedConsole(answers=["r", "", "", ""])

    code = _run(["calibrate", "--proof-mass", "50"], console)

    readings_shown = sum("now:" in line for line in console.lines)
    assert code == 0, f"The calibration still completes, got {code}"
    assert readings_shown == 4, f"3 prompts and 1 refresh, got {readings_shown}"
    assert node.commands.count(b"_LDA_") == 3, "r must not confirm"


def test_any_other_answer_asks_again(node: FakeLoadCellBus) -> None:
    """A typo at a prompt neither confirms nor aborts."""
    console = ScriptedConsole(answers=["yes", "", "", ""])

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 0, f"The calibration still completes, got {code}"
    assert "       Press Enter, or type r or a." in console.lines, console.lines
    assert node.commands.count(b"_LDA_") == 3, "A typo must not confirm"


def test_a_stale_reading_at_a_prompt_is_said(node: FakeLoadCellBus) -> None:
    """A channel the node sends as NaN is not shown as a number."""

    def _go_stale(text: str) -> None:
        if "Hang the proof mass on the LIFT" in text:
            node.send_reading(math.nan, 1.0)
            node.wait_all_handled()

    console = ScriptedConsole(answers=["", "", ""], on_say=_go_stale)

    _run(["calibrate", "--proof-mass", "50"], console)

    assert "       now: no fresh reading" in console.lines, console.lines


def test_a_refused_confirmation_abandons_the_sequence(
    node: FakeLoadCellBus,
) -> None:
    """_E1_ to _LDA_: the node is no longer at a prompt; stop prompting."""

    def _lose_the_prompt(text: str) -> None:
        if "Hang the proof mass on the LIFT" in text:
            node.calibration_stage = None

    console = ScriptedConsole(answers=[""], on_say=_lose_the_prompt)

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"A refused confirmation exits 1, got {code}"
    assert "The node refused _LDA_ (_E1_)" in console.text, console.text


def test_a_aborts_and_nothing_is_written(node: FakeLoadCellBus) -> None:
    """The node is told to abandon the sequence; the old calibration stays."""
    console = ScriptedConsole(answers=["a"])

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"An aborted calibration exits 1, got {code}"
    assert node.commands == [_LD_50G, b"_LDX_"], f"Sent {node.commands}"
    assert "Aborted. Nothing was written." in console.lines, console.lines


def test_ctrl_c_aborts_too(node: FakeLoadCellBus) -> None:
    """Interrupting the tool at a prompt still tells the node to abandon."""

    class _Interrupting(ScriptedConsole):
        def ask(self, prompt: str) -> str:
            raise KeyboardInterrupt

    console = _Interrupting()

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"An interrupted calibration exits 1, got {code}"
    assert node.commands[-1] == b"_LDX_", f"Sent {node.commands}"
    assert "Aborted. Nothing was written." in console.lines, console.lines


def test_a_failed_calibration_says_why(node: FakeLoadCellBus) -> None:
    """The node's reason, in the hydrofoil tool's words."""
    node.calibration_failure = (
        CalibrationStage.SAMPLE_LIFT,
        CalibrationError.SINGULAR_MATRIX,
    )
    console = ScriptedConsole(answers=[""])

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"A failed calibration exits 1, got {code}"
    assert (
        "Interaction matrix is singular -- a cell barely responded"
        in console.text
    ), f"The reason must be said, got {console.text!r}"


def test_a_proof_mass_the_node_rejects_is_said(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_E2_ to _LD_: the node refuses the value."""
    monkeypatch.setattr(fake_load_cell, "_MIN_PROOF_MASS_G", 100.0)
    console = ScriptedConsole()

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"A rejected mass exits 1, got {code}"
    assert "rejected the proof mass" in console.text, console.text


def test_a_calibration_already_running_is_said(node: FakeLoadCellBus) -> None:
    """_E1_ to _LD_: another sequence is still waiting at a prompt."""
    node.calibration_stage = CalibrationStage.PROMPT_DRAG
    console = ScriptedConsole()

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"A refused start exits 1, got {code}"
    assert "already in progress" in console.text, console.text


def test_a_node_gone_quiet_mid_calibration_is_aborted(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No push for too long between stages: abandon, do not hang."""
    monkeypatch.setattr(commands, "_STAGE_TIMEOUT_S", 0.1)
    node.calibration_stalls_at = CalibrationStage.SAMPLE_LIFT
    console = ScriptedConsole(answers=[""])

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"A stalled calibration exits 1, got {code}"
    assert node.commands[-1] == b"_LDX_", "The node must be told to abandon"
    assert "went quiet" in console.text, console.text


def test_a_stage_the_tool_cannot_read_aborts(node: FakeLoadCellBus) -> None:
    """Prompting through a sequence it cannot follow would mislead you."""
    node.before_command_reply = [b"_CAL_\x0a"]
    console = ScriptedConsole()

    code = _run(["calibrate", "--proof-mass", "50"], console)

    assert code == 1, f"An unreadable stage exits 1, got {code}"
    assert node.commands[-1] == b"_LDX_", "The node must be told to abandon"
    assert "cannot follow" in console.text, console.text


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--proof-mass", "0.05"],
        ["--proof-mass", "nan"],
        ["--proof-mass", "x"],
    ],
    ids=["missing", "too-light", "nan", "not-a-number"],
)
def test_the_proof_mass_is_required_and_real(
    node: FakeLoadCellBus, arguments: list[str]
) -> None:
    """No default: the mass on the pulley is the operator's to give."""
    with pytest.raises(SystemExit) as stopped:
        _run(["calibrate", *arguments])

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"
    assert node.writes == [], "Nothing may reach the bus"


# --------------------------------------------------------------------- #
# set-node and set-bitrate
# --------------------------------------------------------------------- #
class _InterruptingConsole(ScriptedConsole):
    """A console whose operator presses Ctrl+C at the first question."""

    def ask(self, prompt: str) -> str:
        """Interrupt instead of answering."""
        raise KeyboardInterrupt


def test_set_node_saves_the_address_and_finds_the_node_there(
    node: FakeLoadCellBus,
) -> None:
    """Commissioning a new node: from the factory address 1 to 108."""
    node.node = 1
    console = ScriptedConsole(answers=["108"])

    code = _run(["--node", "1", "set-node", "108"], console)

    assert code == 0, f"A commissioned node exits 0, got {code}"
    assert node.commands == [b"_CANID_\x6c"], f"Sent {node.commands}"
    assert node.node == 108, "The node must now be at address 108"
    assert "answers at address 108" in console.text, console.text


def test_set_node_needs_the_address_typed_again(node: FakeLoadCellBus) -> None:
    """A typo at the confirmation sends nothing."""
    console = ScriptedConsole(answers=["10"])

    code = _run(["set-node", "107"], console)

    assert code == 1, f"A cancelled change exits 1, got {code}"
    assert node.commands == [], f"Nothing may be sent, got {node.commands}"
    assert "Cancelled" in console.text, console.text


def test_ctrl_c_at_the_confirmation_sends_nothing(
    node: FakeLoadCellBus,
) -> None:
    """Interrupting the question cancels the change."""
    console = _InterruptingConsole()

    code = _run(["set-node", "107"], console)

    assert code == 1, f"An interrupted change exits 1, got {code}"
    assert node.commands == [], f"Nothing may be sent, got {node.commands}"


def test_set_node_says_when_the_node_is_not_heard_at_its_new_address(
    node: FakeLoadCellBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The address was saved, but nobody answers there: say so."""
    monkeypatch.setattr(commands, "_REBOOT_TIMEOUT_S", 0.1)

    def _go_silent(text: str) -> None:
        if "will save address" in text:
            node.streams = False

    console = ScriptedConsole(answers=["107"], on_say=_go_silent)

    code = _run(["set-node", "107"], console)

    assert code == 1, f"An unheard node exits 1, got {code}"
    assert "did not answer at address 107" in console.text, console.text


def test_a_refused_address_is_said(node: FakeLoadCellBus) -> None:
    """The node refuses during a calibration, and keeps its address."""
    node.calibration_stage = CalibrationStage.PROMPT_LIFT
    console = ScriptedConsole(answers=["107"])

    code = _run(["set-node", "107"], console)

    assert code == 1, f"A refused change exits 1, got {code}"
    assert "_E1_" in console.text, console.text
    assert node.node == 108, "The node must keep its address"


def test_set_node_to_its_own_address_changes_nothing(
    node: FakeLoadCellBus,
) -> None:
    """Nothing to do, nothing asked, nothing sent."""
    console = ScriptedConsole()

    code = _run(["set-node", "108"], console)

    assert code == 0, f"Nothing to do exits 0, got {code}"
    assert node.commands == [], f"Nothing may be sent, got {node.commands}"
    assert "already" in console.text, console.text


@pytest.mark.parametrize("address", ["255", "256", "-1", "x"])
def test_set_node_needs_a_node_address(
    node: FakeLoadCellBus, address: str
) -> None:
    """0..254: 255 is the broadcast address, never one node's."""
    with pytest.raises(SystemExit) as stopped:
        _run(["set-node", address])

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"
    assert node.writes == [], "Nothing may reach the bus"


def test_set_bitrate_warns_then_saves_the_rate(node: FakeLoadCellBus) -> None:
    """Every node on the bus must match; the tool says how to reach it."""
    console = ScriptedConsole(answers=["500k"])

    code = _run(["set-bitrate", "500K"], console)

    assert code == 0, f"A saved bitrate exits 0, got {code}"
    assert node.commands == [b"_CAN_\x02"], f"Sent {node.commands}"
    assert node.bitrate_code == 2, "The node must now run at 500K"
    assert "the joints run at 1M" in console.text, console.text
    assert "--bitrate 500K" in console.text, console.text


def test_set_bitrate_needs_the_rate_typed_again(node: FakeLoadCellBus) -> None:
    """A different answer sends nothing."""
    console = ScriptedConsole(answers=["250K"])

    code = _run(["set-bitrate", "500K"], console)

    assert code == 1, f"A cancelled change exits 1, got {code}"
    assert node.commands == [], f"Nothing may be sent, got {node.commands}"


def test_set_bitrate_to_the_current_rate_changes_nothing(
    node: FakeLoadCellBus,
) -> None:
    """The tool hears the node at 1M, so the node runs at 1M already."""
    console = ScriptedConsole()

    code = _run(["set-bitrate", "1M"], console)

    assert code == 0, f"Nothing to do exits 0, got {code}"
    assert node.commands == [], f"Nothing may be sent, got {node.commands}"


def test_a_refused_bitrate_is_said(node: FakeLoadCellBus) -> None:
    """The node refuses during a calibration, and keeps its bitrate."""
    node.calibration_stage = CalibrationStage.PROMPT_LIFT
    console = ScriptedConsole(answers=["500K"])

    code = _run(["set-bitrate", "500K"], console)

    assert code == 1, f"A refused change exits 1, got {code}"
    assert "_E1_" in console.text, console.text
    assert node.bitrate_code == 3, "The node must keep its bitrate"


def test_set_bitrate_needs_a_rate_the_node_has(node: FakeLoadCellBus) -> None:
    """125K, 250K, 500K or 1M only."""
    with pytest.raises(SystemExit) as stopped:
        _run(["set-bitrate", "2M"])

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"

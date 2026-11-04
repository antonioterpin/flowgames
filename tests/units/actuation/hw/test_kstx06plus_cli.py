"""Tests for the KSTX06plus joints' operator tool, on a fake joint bus.

``python -m flowgames.actuation.hw.kstx06plus.cli <command>`` is for the
jobs that need a person at the setup, never during a run. It holds the
operator lock while open, so it is refused while a run uses the bus, and
every failure (a busy bus, no Kvaser driver, a silent joint) ends it with
one line saying why and exit code 1. These tests cover the tool and its
commands that never activate a joint: ``scan``, which lists every node
heard and what it sends; ``watch``, the joints' live angles and then each
one's mean and spread; ``params``, each joint's settings decoded; and
``release``, which brakes every joint and says which were active. They
also cover the commands that move joints through the run's driver:
``move``, which takes one joint to an angle while the others hold where
they stand, says how it settled, and holds it until Enter before
returning every joint to 0 deg (or, with ``--stay``, brakes them where
they are); and ``neutral``, which returns every joint to 0 deg and says
where each one ended up; and ``test``, the self-test, which sends each
joint in turn to the angle and back to 0 deg, checks each settles, and
ends with a table and how many joints passed. Whatever happens,
``Ctrl+C`` included, every joint ends braked. Last, the settings:
``set-node`` and ``set-bitrate`` listen first, refusing a joint not
heard and an address already taken, ask for the new value typed again,
save it, then check: the joint heard at its new address, or gone quiet
at the old bitrate.

Every angle the tool takes or shows is in the foil's frame, as a run's:
odd joints turn positive their own way, even joints the other way, so the
tool sends an even joint the negative of the angle asked for.

The tool talks through a console; a scripted one stands in for the
terminal, recording what is said, and lets a test send frames as soon as
the tool starts listening.
"""

from __future__ import annotations

import runpy
import struct
import sys
from collections.abc import Callable, Iterator, Sequence

import pytest

from flowgames.actuation.hw.kstx06plus.cli import cli as cli_module
from flowgames.actuation.hw.kstx06plus.cli import commands, motion
from flowgames.actuation.hw.kstx06plus.cli.bus import HeardFrame, JointBus
from flowgames.actuation.hw.kstx06plus.protocol import (
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusReply,
    MessageType,
    arbitration_id,
    parse_arbitration_id,
)
from flowgames.can import CanBusLock
from tests.support.fake_canlib import EXT, FakeCanlib, FakeFrame, patch_canlib
from tests.support.fake_kstx06plus import DUMP_VALUES, FakeKstx06PlusBus

_BUS = "flowgames.actuation.hw.kstx06plus.cli.bus"
_DRIVER = "flowgames.actuation.hw.kstx06plus.actuator"

NODES = (101, 102, 103, 104, 105, 106, 107)

_DIAG = Kstx06PlusDiagnosticCommand().to_bytes()

# Bound for the tests that expect a timeout: long enough to be a real
# wait, short enough to keep the suite fast.
_SHORT_TIMEOUT_S = 0.1


class ScriptedConsole:
    """A terminal stand-in: records what is said, answers what is asked."""

    def __init__(
        self,
        answers: Sequence[str | BaseException] = (),
        on_say: Callable[[str], None] | None = None,
        on_ask: Callable[[str], None] | None = None,
    ) -> None:
        """Answer each question with the next scripted answer, in order.

        An exception among the answers is raised instead, as Ctrl+C at a
        prompt raises ``KeyboardInterrupt``.
        """
        self.lines: list[str] = []
        self._answers = list(answers)
        self._on_say = on_say
        self._on_ask = on_ask

    def say(self, text: str) -> None:
        """Record a line, and let the test react to it."""
        self.lines.append(text)
        if self._on_say is not None:
            self._on_say(text)

    def ask(self, prompt: str) -> str:
        """Record the prompt, let the test react, and give the next answer."""
        self.lines.append(prompt)
        if self._on_ask is not None:
            self._on_ask(prompt)
        answer = self._answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    @property
    def text(self) -> str:
        """Everything said and asked, one line each."""
        return "\n".join(self.lines)

    def line_for(self, start: str) -> str:
        """The first line starting with ``start``."""
        matches = [line for line in self.lines if line.startswith(start)]
        assert matches, f"No line starts with {start!r}: {self.lines}"
        return matches[0]


@pytest.fixture
def make_firmware(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Sequence[int]], FakeKstx06PlusBus]:
    """Factory wiring fake joints at the given nodes into the tool.

    Both the passive bus and the run's driver open the same channel. To
    keep the suite fast, a joint counts as settled after 0.1 s within
    tolerance, not 0.5 s, and the settings commands listen for 0.1 s, not
    1 s, to see who is on the bus.
    """
    monkeypatch.setattr(motion, "_SETTLE_HOLD_S", 0.1)
    monkeypatch.setattr(commands, "_LISTEN_S", 0.1)
    monkeypatch.setattr(cli_module, "attach_console", lambda *_a, **_k: None)
    monkeypatch.setattr(cli_module.gg, "finish", lambda: None)
    monkeypatch.setattr(cli_module, "_REPLY_TIMEOUT_S", _SHORT_TIMEOUT_S)

    def _make(nodes: Sequence[int]) -> FakeKstx06PlusBus:
        fake = FakeKstx06PlusBus(nodes)
        patch_canlib(monkeypatch, FakeCanlib(fake), module=_BUS)
        patch_canlib(monkeypatch, FakeCanlib(fake), module=_DRIVER)
        return fake

    return _make


@pytest.fixture
def firmware(
    make_firmware: Callable[[Sequence[int]], FakeKstx06PlusBus],
) -> FakeKstx06PlusBus:
    """The seven joints, 101 to 107, on a fake Kvaser channel."""
    return make_firmware(NODES)


def _run(argv: list[str], console: ScriptedConsole | None = None) -> int:
    """Run the tool as ``python -m flowgames.actuation.hw.kstx06plus.cli``."""
    return cli_module.main(argv, console=console or ScriptedConsole())


def _on(start: str, action: Callable[[], None]) -> Callable[[str], None]:
    """Do ``action`` once the tool says a line starting with ``start``."""

    def _on_say(text: str) -> None:
        if text.startswith(start):
            action()

    return _on_say


def _ticks(firmware: FakeKstx06PlusBus, count: int) -> Callable[[], None]:
    """Every streaming joint sends ``count`` more telemetry frames."""

    def _send() -> None:
        for _ in range(count):
            firmware.tick()

    return _send


# --------------------------------------------------------------------- #
# The tool
# --------------------------------------------------------------------- #
def test_a_busy_bus_ends_with_one_line_saying_why(
    firmware: FakeKstx06PlusBus,
) -> None:
    """During a run the tool is refused, sends nothing, and says so."""
    console = ScriptedConsole()

    with CanBusLock(0, "run"):
        code = _run(["release"], console)

    assert code == 1, f"A busy bus must exit with code 1, got {code}"
    assert (
        "A FlowGames run is using CAN channel 0" in console.text
    ), f"The refusal must be said, got {console.text!r}"
    assert firmware.writes == [], "A refused tool must send nothing"


def test_the_tool_locks_the_channel_it_is_told(
    firmware: FakeKstx06PlusBus,
) -> None:
    """--channel picks the channel, and so the lock the tool needs."""
    console = ScriptedConsole()

    with CanBusLock(1, "run"):
        refused = _run(["--channel", "1", "release"], console)
        allowed = _run(["--channel", "0", "release"])

    assert refused == 1, "A run on channel 1 must refuse the tool there"
    assert "CAN channel 1" in console.text, console.text
    assert allowed == 0, "A run on channel 1 leaves channel 0 free"


def test_without_canlib_the_tool_says_so(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No Kvaser driver is one line and exit code 1, not a traceback."""
    monkeypatch.setattr(f"{_BUS}._canlib_module", None)
    console = ScriptedConsole()

    code = _run(["scan"], console)

    assert code == 1, f"No driver must exit with code 1, got {code}"
    assert "canlib" in console.text, console.text


def test_the_tool_runs_as_a_module(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``python -m ...kstx06plus.cli`` reaches the same entry point."""
    monkeypatch.setattr(sys, "argv", ["cli", "--help"])

    with pytest.raises(SystemExit) as stopped:
        runpy.run_module(
            "flowgames.actuation.hw.kstx06plus.cli", run_name="__main__"
        )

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


def test_the_tool_releases_the_bus_when_done(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Once the tool exits, a run may start."""
    _run(["release"])

    assert firmware.close_calls == 1, "The tool must close the channel"
    with CanBusLock(0, "run") as run:
        assert run.held, "The tool must release the operator lock"


def test_ctrl_c_ends_a_command_with_one_line(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No traceback: one line, exit code 1, the bus released."""

    def _interrupt(self: JointBus, node: int) -> dict[str, str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(JointBus, "read_parameters", _interrupt)
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 1, f"An interrupted command exits 1, got {code}"
    assert console.lines[-1] == "Interrupted.", console.lines
    assert firmware.close_calls == 1, "The bus must still be released"


@pytest.mark.parametrize(
    "argv",
    [
        ["params", "--node", "255"],
        ["params", "--node", "-1"],
        ["params", "--node", "joint"],
        ["--bitrate", "100K", "scan"],
        ["scan", "--seconds", "0"],
        ["watch", "--seconds", "nan"],
    ],
    ids=[
        "broadcast-node",
        "negative-node",
        "named-node",
        "100k",
        "no-scan",
        "nan-watch",
    ],
)
def test_a_usage_mistake_exits_2_before_the_bus_is_opened(
    firmware: FakeKstx06PlusBus, argv: list[str]
) -> None:
    """A node, bitrate or duration the tool cannot use is argparse's error."""
    with pytest.raises(SystemExit) as stopped:
        _run(argv)

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"
    assert not firmware.bus_on, "The bus must not even be opened"


# --------------------------------------------------------------------- #
# scan
# --------------------------------------------------------------------- #
def _load_cell_frame() -> FakeFrame:
    """One of the load cell's untagged lift/drag frames, from node 108."""
    return FakeFrame(
        id_=arbitration_id(MessageType.TELEMETRY, 108),
        data=struct.pack("<ff", 1.0, 2.0),
        dlc=8,
        flags=EXT,
    )


def test_scan_lists_every_node_heard_with_what_it_sends(
    firmware: FakeKstx06PlusBus,
) -> None:
    """One row per node: what it sends, how often, and its latest value.

    A calibrated joint sends angles, an uncalibrated one raw ADC counts in
    _TP_, one in assembly mode raw counts in _ADC_; another node, such as
    the load cell, shows up too. The scan only listens.
    """
    firmware.joints[101].angle_deg = 3.0
    firmware.joints[102].calibrated = False
    firmware.joints[103].assembly = True
    firmware.joints[103].adc_count = 1234

    def _send() -> None:
        _ticks(firmware, 4)()
        firmware.push(_load_cell_frame())

    console = ScriptedConsole(on_say=_on("Listening", _send))

    code = _run(["scan", "--seconds", "0.5"], console)

    assert code == 0, f"A scan hearing every joint exits 0, got {code}"
    row = console.line_for("101 ")
    assert "_AA_ angle" in row, row
    assert "10 Hz" in row, f"5 frames in 0.5 s is 10 Hz: {row}"
    assert "+3.000 deg" in row, row
    uncalibrated, assembly = console.line_for("102 "), console.line_for("103 ")
    assert "_TP_ raw ADC (uncalibrated)" in uncalibrated, uncalibrated
    assert "2048 counts" in uncalibrated, uncalibrated
    assert "_ADC_ raw ADC (assembly mode)" in assembly, assembly
    assert "1234 counts" in assembly, assembly
    assert "untagged" in console.line_for("108 "), "The load cell is listed"
    assert "All 7 joints heard." in console.lines, console.lines
    assert firmware.writes == [], "A scan must send nothing"


def test_scan_names_the_joints_it_did_not_hear(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A missing joint is named, and the scan exits 1."""
    firmware.joints[105].streams = False
    console = ScriptedConsole()

    code = _run(["scan", "--seconds", "0.2"], console)

    assert code == 1, f"A joint not heard must exit 1, got {code}"
    assert "Joints not heard: 105." in console.lines, console.lines


def test_scan_warns_of_another_sender(firmware: FakeKstx06PlusBus) -> None:
    """Another tool commanding a joint is said, with what it sent."""
    console = ScriptedConsole(
        on_say=_on(
            "Listening",
            lambda: firmware.command_from_another_sender(103, _DIAG),
        )
    )

    _run(["scan", "--seconds", "0.2"], console)

    assert (
        "Another sender sent _DIAG_ to node 103" in console.text
    ), console.text


def test_scan_with_nothing_heard_ends_with_an_error(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A silent bus is a power, wiring or bitrate problem: said, exit 1."""
    for joint in firmware.joints.values():
        joint.streams = False
    console = ScriptedConsole()

    code = _run(["scan", "--seconds", "0.2"], console)

    assert code == 1, f"Nothing heard must exit 1, got {code}"
    assert "Nothing heard on CAN channel 0 at 1M" in console.text, console.text


# --------------------------------------------------------------------- #
# watch
# --------------------------------------------------------------------- #
def _moves_101_to(
    firmware: FakeKstx06PlusBus, angles: Sequence[float]
) -> Callable[[], None]:
    """Joint 101 reports each angle in turn; every other joint ticks too."""

    def _send() -> None:
        for angle in angles:
            firmware.joints[101].angle_deg = angle
            firmware.tick()

    return _send


def test_watch_reports_each_joints_mean_and_spread(
    firmware: FakeKstx06PlusBus,
) -> None:
    """For the setup checks: where each joint sits, and its sensor's noise."""
    firmware.joints[101].angle_deg = 1.0
    console = ScriptedConsole(
        on_say=_on("Watching", _moves_101_to(firmware, [2.0, 3.0]))
    )

    code = _run(["watch", "--seconds", "0.3"], console)

    assert code == 0, f"Watching exits 0, got {code}"
    assert (
        "101: 3 angles, mean +2.000 deg, std 1.000 deg, min +1.000 deg, "
        "max +3.000 deg" in console.lines
    ), console.lines
    assert (
        "104: 3 angles, mean +0.000 deg, std 0.000 deg, min +0.000 deg, "
        "max +0.000 deg" in console.lines
    ), console.lines


def test_watch_only_the_joints_asked_for(firmware: FakeKstx06PlusBus) -> None:
    """--node narrows the watch; the others are left out of it."""
    console = ScriptedConsole()

    _run(["watch", "--seconds", "0.2", "--node", "103"], console)

    assert any(line.startswith("103: ") for line in console.lines), console
    assert not any(
        line.startswith("101: ") for line in console.lines
    ), f"Joint 101 was not asked for: {console.lines}"


def test_watch_says_which_joints_sent_no_angle(
    firmware: FakeKstx06PlusBus,
) -> None:
    """An uncalibrated joint sends no angle: said, and the watch exits 1."""
    firmware.joints[102].calibrated = False
    console = ScriptedConsole()

    code = _run(["watch", "--seconds", "0.2"], console)

    assert code == 1, f"A joint with no angle must exit 1, got {code}"
    assert "102: no angle heard." in console.lines, console.lines


def test_watch_shows_the_latest_angles_as_it_goes(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While it collects, the tool shows where the joints are."""
    monkeypatch.setattr(commands, "_WATCH_REPORT_PERIOD_S", 0.1)
    firmware.joints[101].angle_deg = 3.0
    console = ScriptedConsole()

    _run(["watch", "--seconds", "0.3"], console)

    assert any(
        line.startswith("  101 +3.000  102 +0.000") for line in console.lines
    ), f"The latest angles must be shown as it goes, got {console.lines}"


def test_ctrl_c_during_watch_gives_the_summary_so_far(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopping a long watch early still gives its numbers."""
    real_frames = JointBus.frames

    def _frames_then_interrupt(
        self: JointBus, seconds: float
    ) -> Iterator[HeardFrame]:
        yield from real_frames(self, 0.05)
        raise KeyboardInterrupt

    monkeypatch.setattr(JointBus, "frames", _frames_then_interrupt)
    console = ScriptedConsole()

    code = _run(["watch", "--seconds", "60"], console)

    assert code == 0, f"A watch stopped early still exits 0, got {code}"
    assert any(
        line.startswith("Stopped early after") for line in console.lines
    ), console.lines
    assert any(
        line.startswith("101: 1 angle,") for line in console.lines
    ), console.lines


# --------------------------------------------------------------------- #
# params
# --------------------------------------------------------------------- #
def _dump(**changes: str) -> dict[str, str]:
    """Joint 103's dump as the firmware sends it, with some values changed."""
    return DUMP_VALUES | {"addr": "0x67", "can_addr": "0x67"} | changes


def test_a_joints_settings_are_decoded_into_lines_a_person_can_read() -> None:
    """Every setting of the dump, with its unit, one line each."""
    lines = commands.describe_parameters(_dump())

    assert lines == [
        "CAN address:      0x67 (103)",
        "CAN bitrate:      1M",
        "Travel limit:     ±12.000 deg",
        "ADC counts/deg:   91.022",
        "PID gains:        P 0.001000, I 0.000000, D 0.000000",
        "Dead band:        off",
        "Current:          trip at 0.900 A, jiggle test up to 0.150 A",
        "Telemetry period: 10 ms",
        "Input filter:     IIR off (cut-off 20.000 Hz)",
        "Front end:        gain 4.700 (Rf/Rin), DAC pivot 2048, "
        "INA219 at 0x40",
    ], lines


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"adc_per_angle_milli": "0"}, "ADC counts/deg:   0 (uncalibrated)"),
        (
            {"deadband_deg_milli": "50", "deadband_hold_i": "1"},
            "Dead band:        ±0.050 deg, integral held inside it",
        ),
        (
            {"deadband_deg_milli": "50", "deadband_hold_i": "0"},
            "Dead band:        ±0.050 deg, output zero inside it",
        ),
        (
            {"iir_enabled": "1", "iir_fc_milli_hz": "5000"},
            "Input filter:     IIR on, cut-off 5.000 Hz",
        ),
        ({"can_bitrate": "2"}, "CAN bitrate:      500K"),
        ({"can_bitrate": "7"}, "CAN bitrate:      code 7"),
        (
            {"pid_d_micro": "-25"},
            "PID gains:        P 0.001000, I 0.000000, D -0.000025",
        ),
    ],
    ids=[
        "uncalibrated",
        "dead-band-held",
        "dead-band-zero",
        "iir-on",
        "500k",
        "unknown-bitrate",
        "negative-gain",
    ],
)
def test_each_setting_reads_as_it_means(
    changes: dict[str, str], expected: str
) -> None:
    """A setting off its default reads as what it does."""
    lines = commands.describe_parameters(_dump(**changes))

    assert expected in lines, lines


def test_a_setting_the_tool_does_not_know_is_shown_as_sent() -> None:
    """A newer firmware's extra setting is still shown, not dropped."""
    lines = commands.describe_parameters(_dump(new_setting="5"))

    assert lines[-1] == "new_setting: 5", lines


def test_params_prints_each_joints_settings(
    firmware: FakeKstx06PlusBus,
) -> None:
    """--node picks the joints; each one's settings come under its name."""
    console = ScriptedConsole()

    code = _run(["params", "--node", "103", "--node", "104"], console)

    assert code == 0, f"Reading two joints exits 0, got {code}"
    assert "Joint 103:" in console.lines, console.lines
    assert "  CAN address:      0x67 (103)" in console.lines, console.lines
    assert "Joint 104:" in console.lines, console.lines
    assert "  CAN address:      0x68 (104)" in console.lines, console.lines
    assert not any(
        line.startswith("Joint 101") for line in console.lines
    ), "Only the joints asked for"


def test_params_without_node_reads_all_seven(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The default is every joint, 101 to 107, in turn."""
    console = ScriptedConsole()

    _run(["params"], console)

    headers = [line for line in console.lines if line.startswith("Joint ")]
    assert headers == [f"Joint {n}:" for n in NODES], headers


def test_params_carries_on_past_a_silent_joint(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint that does not answer is said; the others are still read."""
    firmware.joints[105].answers = False
    console = ScriptedConsole()

    code = _run(["params"], console)

    assert code == 1, f"A silent joint must exit 1, got {code}"
    after = console.lines[console.lines.index("Joint 105:") + 1]
    assert "Joint node 105 did not answer" in after, console.lines
    assert "Joint 106:" in console.lines, "The joints after it are still read"


# --------------------------------------------------------------------- #
# release
# --------------------------------------------------------------------- #
def test_release_brakes_every_joint_and_says_what_each_was(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The way out after a crash: every joint braked, the active ones named."""
    firmware.joints[104].active = True
    console = ScriptedConsole()

    code = _run(["release"], console)

    assert code == 0, f"A release every joint answered exits 0, got {code}"
    assert "was active" in console.line_for("Joint 104:"), console.lines
    assert (
        console.line_for("Joint 101:") == "Joint 101: already braked."
    ), "A joint already braked must be said to be"
    assert not any(
        joint.active for joint in firmware.joints.values()
    ), "Every joint must be braked"


def test_release_says_which_joints_did_not_answer(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint that does not answer is named; the others are still braked."""
    firmware.joints[105].answers = False
    firmware.joints[106].active = True
    console = ScriptedConsole()

    code = _run(["release"], console)

    assert code == 1, f"A joint not answering must exit 1, got {code}"
    assert "Joint node 105 did not answer" in console.text, console.lines
    assert not firmware.joints[106].active, "Joint 106 must still be braked"


def test_release_only_the_joints_asked_for(
    firmware: FakeKstx06PlusBus,
) -> None:
    """--node picks the joints; nothing is sent to the others."""
    _run(["release", "--node", "104"])

    sent_to = {arbitration_id(MessageType.COMMAND, 104)}
    assert {
        frame.id for frame in firmware.writes
    } == sent_to, "Only joint 104 may be sent _DIAG_"


# --------------------------------------------------------------------- #
# move
# --------------------------------------------------------------------- #
def _all_braked(firmware: FakeKstx06PlusBus) -> bool:
    """Whether every joint is in DIAG mode, its motor braked."""
    return not any(joint.active for joint in firmware.joints.values())


_MOVE_103 = ["move", "--node", "103", "--angle", "2.5"]


def test_move_takes_one_joint_there_holds_it_then_returns_every_joint(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Joint 103 to +2.5 deg, held until Enter, then all to 0 and braked."""
    console = ScriptedConsole(answers=[""])

    code = _run(_MOVE_103, console)

    assert code == 0, f"A move that settled exits 0, got {code}"
    assert (
        "Joint 103 settled at +2.500 deg (error +0.000 deg)" in console.text
    ), console.text
    assert 2.5 in firmware.setpoints[103], "Joint 103 must be sent +2.5 deg"
    assert any(
        "Enter to return every joint to 0 deg" in line for line in console.lines
    ), f"The tool must hold until Enter: {console.lines}"
    assert (
        firmware.setpoints[103][-1] == 0.0
    ), "After Enter, joint 103 must be returned to 0 deg"
    assert "Every joint at 0 deg and braked." in console.lines, console.lines
    assert _all_braked(firmware), "Every joint must end braked"
    with CanBusLock(0, "run") as run:
        assert run.held, "The tool must release the operator lock"


@pytest.mark.parametrize("angle", [10.0, -10.0], ids=["plus-10", "minus-10"])
def test_move_reaches_the_ten_degree_ceiling(
    firmware: FakeKstx06PlusBus, angle: float
) -> None:
    """The tool may send a joint as far as the travel ceiling, 10 deg.

    So the joints can be checked out to where a run may take them, beyond
    a run's default 5 deg.
    """
    console = ScriptedConsole(answers=[""])

    code = _run(["move", "--node", "103", "--angle", f"{angle:g}"], console)

    assert code == 0, f"A move that settled exits 0, got {code}"
    assert (
        angle in firmware.setpoints[103]
    ), f"Joint 103 must be sent {angle:+g} deg: {firmware.setpoints[103]}"
    assert (
        f"Joint 103 settled at {angle:+.3f} deg" in console.text
    ), console.text


def test_move_holds_the_other_joints_where_they_stand(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Only the joint asked for moves; the others hold their own angle."""
    firmware.joints[101].angle_deg = 1.5
    held: dict[int, set[float]] = {}

    def _note_setpoints(_prompt: str) -> None:
        held.update({n: set(firmware.setpoints[n]) for n in (101, 104)})

    console = ScriptedConsole(answers=[""], on_ask=_note_setpoints)

    _run(_MOVE_103, console)

    assert held[101] == {1.5}, f"Joint 101 must hold 1.5 deg, got {held}"
    assert held[104] == {0.0}, f"Joint 104 must hold 0 deg, got {held}"


def test_move_with_stay_brakes_every_joint_where_it_is(
    firmware: FakeKstx06PlusBus,
) -> None:
    """--stay: no prompt, no return; joint 103 is left braked at -2.5 deg."""
    console = ScriptedConsole()

    code = _run(["move", "--node", "103", "--angle", "-2.5", "--stay"], console)

    assert code == 0, f"A move that settled exits 0, got {code}"
    assert (
        firmware.setpoints[103][-1] == -2.5
    ), "With --stay, joint 103 must not be returned to 0 deg"
    assert firmware.joints[103].angle_deg == -2.5, "It stays at -2.5 deg"
    assert _all_braked(firmware), "Every joint must end braked"


def test_a_joint_that_does_not_settle_is_said_and_every_joint_returned(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A stuck joint: how far off it stayed, then all to 0 and braked."""
    firmware.joints[103].follows = False
    console = ScriptedConsole()

    code = _run([*_MOVE_103, "--timeout", "0.3"], console)

    assert code == 1, f"A joint that did not settle must exit 1, got {code}"
    assert (
        "Joint 103 did not settle within 0.2 deg of +2.500 deg in 0.3 s"
        in console.text
    ), console.text
    assert "it stayed at +0.000 deg" in console.text, console.text
    assert _all_braked(firmware), "Every joint must end braked"


def test_ctrl_c_during_move_returns_every_joint_and_releases_them(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Ctrl+C at the prompt: back to 0 deg and braked, then exit 1."""
    console = ScriptedConsole(answers=[KeyboardInterrupt()])

    code = _run(_MOVE_103, console)

    assert code == 1, f"An interrupted move exits 1, got {code}"
    assert "Interrupted" in console.text, console.text
    assert (
        firmware.setpoints[103][-1] == 0.0
    ), "Joint 103 must still be returned to 0 deg"
    assert _all_braked(firmware), "Every joint must end braked"
    with CanBusLock(0, "run") as run:
        assert run.held, "The tool must release the operator lock"


def test_move_is_refused_during_a_run(firmware: FakeKstx06PlusBus) -> None:
    """The joints are the run's: nothing is sent, and the tool says so."""
    console = ScriptedConsole()

    with CanBusLock(0, "run"):
        code = _run(_MOVE_103, console)

    assert code == 1, f"A busy bus must exit with code 1, got {code}"
    assert (
        "A FlowGames run is using CAN channel 0" in console.text
    ), console.text
    assert firmware.writes == [], "A refused move must send nothing"


def test_move_with_a_silent_joint_activates_nothing(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every joint must be heard before any is activated."""
    monkeypatch.setattr(cli_module, "_STARTUP_TIMEOUT_S", _SHORT_TIMEOUT_S)
    firmware.joints[105].streams = False
    console = ScriptedConsole()

    code = _run(_MOVE_103, console)

    assert code == 1, f"A silent joint must exit 1, got {code}"
    assert (
        "No _AA_ telemetry from joint node(s) [105]" in console.text
    ), console.text
    assert not any(
        bytes(frame.data) == b"_ACTIVE_" for frame in firmware.writes
    ), "No joint may be activated"


@pytest.mark.parametrize(
    "argv",
    [
        ["move", "--node", "103", "--angle", "10.5"],
        ["move", "--node", "103", "--angle", "-11"],
        ["move", "--node", "103", "--angle", "nan"],
        ["move", "--angle", "2"],
        ["move", "--node", "103"],
        ["move", "--node", "103", "--angle", "1", "--tolerance", "0"],
        ["move", "--node", "103", "--angle", "1", "--timeout", "0"],
    ],
    ids=[
        "past-10-deg",
        "past-minus-10-deg",
        "nan-angle",
        "no-node",
        "no-angle",
        "no-tolerance",
        "no-timeout",
    ],
)
def test_a_move_the_tool_will_not_make_is_a_usage_error(
    firmware: FakeKstx06PlusBus, argv: list[str]
) -> None:
    """Past +/-5 deg, or missing what to move where: exit 2, bus unopened."""
    with pytest.raises(SystemExit) as stopped:
        _run(argv)

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"
    assert not firmware.bus_on, "The bus must not even be opened"


# --------------------------------------------------------------------- #
# neutral
# --------------------------------------------------------------------- #
def test_neutral_returns_every_joint_to_zero_and_brakes_them(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Every joint to 0 deg, each one's final angle said, all braked."""
    firmware.joints[101].angle_deg = 2.0
    firmware.joints[104].angle_deg = -3.0
    console = ScriptedConsole()

    code = _run(["neutral"], console)

    assert code == 0, f"A neutral every joint reached exits 0, got {code}"
    assert "Joint 101: +0.000 deg" in console.lines, console.lines
    assert "Joint 104: +0.000 deg" in console.lines, console.lines
    assert "Every joint at 0 deg and braked." in console.lines, console.lines
    assert all(
        firmware.setpoints[n][-1] == 0.0 for n in NODES
    ), "Every joint's last setpoint must be 0 deg"
    assert _all_braked(firmware), "Every joint must end braked"


def test_neutral_names_a_joint_that_did_not_get_there(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stuck joint is named with where it stayed; every joint is braked."""
    monkeypatch.setattr(cli_module, "_NEUTRAL_TIMEOUT_S", 0.2)
    firmware.joints[104].angle_deg = 3.0
    firmware.joints[104].follows = False
    console = ScriptedConsole()

    code = _run(["neutral"], console)

    assert code == 1, f"A joint not at 0 deg must exit 1, got {code}"
    assert (
        "Joint 104: -3.000 deg, not at 0 deg" in console.lines
    ), f"Joint 104's own +3 deg is -3 deg in the foil's frame: {console.lines}"
    assert (
        "1 joint did not reach 0 deg; every joint is braked." in console.lines
    ), console.lines
    assert _all_braked(firmware), "Every joint must end braked"


# --------------------------------------------------------------------- #
# test: the self-test
# --------------------------------------------------------------------- #
def _rows(console: ScriptedConsole, node: int) -> list[list[str]]:
    """The self-test table's rows for ``node``, split into fields.

    A row is: joint, target, settled, settle time (``-`` or two fields,
    ``0.84 s``), final error, overshoot, back at 0; so the last three
    fields are always the error, the overshoot and back at 0.
    """
    return [
        fields
        for line in console.lines
        if (fields := line.split())
        and fields[0] == str(node)
        and len(fields) >= 7
    ]


def test_the_self_test_passes_joints_that_settle_there_and_back(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Each joint to the angle and back: a row each, and all passed."""
    console = ScriptedConsole()

    code = _run(
        ["test", "--node", "101", "--node", "103", "--angle", "1"], console
    )

    assert code == 0, f"A self-test every joint passed exits 0, got {code}"
    assert (
        "Joint 101 to +1.000 deg: settled in" in console.text
    ), f"Progress must be said as it goes: {console.lines}"
    assert any(
        line.startswith("Joint  Target  Settled") for line in console.lines
    ), f"The table must have its header: {console.lines}"
    for node in (101, 103):
        (row,) = _rows(console, node)
        assert row[1:3] == ["+1.000", "yes"], f"{node} settled: {row}"
        assert row[-3:] == ["+0.000", "0.000", "yes"], f"{node} is back: {row}"
        assert 1.0 in firmware.setpoints[node], f"{node} was sent +1 deg"
    assert "2 of 2 joints passed." in console.lines, console.lines
    assert _all_braked(firmware), "Every joint must end braked"
    with CanBusLock(0, "run") as run:
        assert run.held, "The tool must release the operator lock"


def test_the_self_test_leaves_the_joints_not_asked_for_holding(
    firmware: FakeKstx06PlusBus,
) -> None:
    """--node narrows the test; the other joints only hold, then return."""
    firmware.joints[104].angle_deg = 0.5
    console = ScriptedConsole()

    _run(["test", "--node", "103", "--angle", "1"], console)

    assert _rows(console, 104) == [], "Joint 104 was not asked for"
    assert (
        firmware.setpoints[104][0] == 0.5
    ), "Joint 104 must first be held where it stood"
    assert max(abs(angle) for angle in firmware.setpoints[104]) == (
        pytest.approx(0.5)
    ), "Joint 104 must never be sent past 0.5 deg"


def test_a_joint_that_does_not_settle_fails_and_the_test_carries_on(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A stuck joint fails its row; the joints after it are still tested.

    A 0.5 deg move takes about 0.21 s at the joints' limits, so 0.6 s is
    enough for the joints that move, and short for the one that is stuck.
    """
    firmware.joints[103].follows = False
    console = ScriptedConsole()

    code = _run(
        [
            "test",
            *("--node", "101", "--node", "103", "--node", "104"),
            *("--angle", "0.5", "--timeout", "0.6"),
        ],
        console,
    )

    assert code == 1, f"A joint that failed must exit 1, got {code}"
    (row,) = _rows(console, 103)
    assert row[1:4] == ["+0.500", "no", "-"], f"103 did not settle: {row}"
    assert row[-3] == "-0.500", f"103 stayed 0.5 deg short: {row}"
    (after,) = _rows(console, 104)
    assert after[2] == "yes", f"Joint 104 must still be tested: {after}"
    assert "2 of 3 joints passed." in console.lines, console.lines
    assert _all_braked(firmware), "Every joint must end braked"


def test_a_joint_that_does_not_come_back_fails(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settling at the angle is not enough: it must settle back at 0 too.

    The joint already stands at +1 deg and is stuck there, so it settles
    at once, then never comes back.
    """
    monkeypatch.setattr(cli_module, "_NEUTRAL_TIMEOUT_S", _SHORT_TIMEOUT_S)
    firmware.joints[101].angle_deg = 1.0
    firmware.joints[101].follows = False
    console = ScriptedConsole()

    code = _run(
        ["test", "--node", "101", "--angle", "1", "--timeout", "0.3"], console
    )

    assert code == 1, f"A joint not back at 0 must exit 1, got {code}"
    (row,) = _rows(console, 101)
    assert row[2] == "yes", f"It did settle at +1 deg: {row}"
    assert row[-1] == "no", f"It did not come back: {row}"
    assert "not back at 0 deg (at +1.000 deg)" in console.text, console.lines
    assert "0 of 1 joint passed." in console.lines, console.lines
    assert _all_braked(firmware), "Every joint must end braked"


def test_both_directions_adds_the_negative_angle(
    firmware: FakeKstx06PlusBus,
) -> None:
    """--both-directions: +angle and back, then -angle and back."""
    console = ScriptedConsole()

    code = _run(
        ["test", "--node", "103", "--angle", "1", "--both-directions"],
        console,
    )

    assert code == 0, f"A joint that passed both ways exits 0, got {code}"
    targets = [row[1] for row in _rows(console, 103)]
    assert targets == ["+1.000", "-1.000"], f"Both directions: {targets}"
    assert -1.0 in firmware.setpoints[103], "103 was sent -1 deg"


def test_the_self_test_runs_every_joint_by_default(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Without --node, the seven joints in turn, 101 first."""
    console = ScriptedConsole()

    code = _run(["test", "--angle", "0.5"], console)

    assert code == 0, f"A self-test every joint passed exits 0, got {code}"
    tested = [
        int(fields[0])
        for line in console.lines
        if (fields := line.split()) and fields[0].isdigit() and len(fields) >= 7
    ]
    assert tested == list(NODES), f"Every joint in order: {tested}"
    assert "7 of 7 joints passed." in console.lines, console.lines


def test_the_self_test_reaches_the_ten_degree_ceiling(
    firmware: FakeKstx06PlusBus,
) -> None:
    """``test --angle 10`` sends each joint to +10 deg and back."""
    console = ScriptedConsole()

    code = _run(["test", "--node", "103", "--angle", "10"], console)

    assert code == 0, f"A self-test the joint passed exits 0, got {code}"
    assert (
        10.0 in firmware.setpoints[103]
    ), f"Joint 103 must be sent +10 deg: {firmware.setpoints[103]}"
    assert "1 of 1 joint passed." in console.lines, console.lines


def test_the_self_test_defaults_are_the_agreed_ones() -> None:
    """+5 deg, within 0.2 deg for 0.5 s straight, 5 s each, one direction."""
    args = cli_module.build_parser().parse_args(["test"])

    assert args.angle == 5.0, f"The default angle is 5 deg, got {args.angle}"
    assert args.tolerance == 0.2, f"Default tolerance 0.2, got {args.tolerance}"
    assert args.timeout == 5.0, f"Default timeout 5 s, got {args.timeout}"
    assert not args.both_directions, "One direction by default"
    assert motion._SETTLE_HOLD_S == 0.5, "Settled means 0.5 s straight"


def test_ctrl_c_during_the_self_test_returns_every_joint(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Interrupted after one joint: all back to 0 deg, braked, exit 1."""

    def _interrupt_after_101(text: str) -> None:
        if text.startswith("Joint 101 to"):
            raise KeyboardInterrupt

    console = ScriptedConsole(on_say=_interrupt_after_101)

    code = _run(
        ["test", "--node", "101", "--node", "103", "--angle", "1"], console
    )

    assert code == 1, f"An interrupted self-test exits 1, got {code}"
    assert "Interrupted" in console.text, console.text
    assert len(_rows(console, 101)) == 1, "Joint 101's row, as far as it got"
    assert _rows(console, 103) == [], "Joint 103 was never tested"
    assert 1.0 not in firmware.setpoints[103], "Joint 103 never moved"
    assert _all_braked(firmware), "Every joint must end braked"


def test_the_self_test_is_refused_during_a_run(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The joints are the run's: nothing is sent, and the tool says so."""
    console = ScriptedConsole()

    with CanBusLock(0, "run"):
        code = _run(["test", "--node", "103"], console)

    assert code == 1, f"A busy bus must exit with code 1, got {code}"
    assert firmware.writes == [], "A refused self-test must send nothing"


@pytest.mark.parametrize(
    "angle",
    ["0", "-1", "10.5", "nan"],
    ids=["zero", "negative", "past-10", "nan"],
)
def test_the_self_test_angle_is_a_size_up_to_10_deg(
    firmware: FakeKstx06PlusBus, angle: str
) -> None:
    """--angle is how far to go each way: above 0, at most 10 deg."""
    with pytest.raises(SystemExit) as stopped:
        _run(["test", "--angle", angle])

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"
    assert not firmware.bus_on, "The bus must not even be opened"


# --------------------------------------------------------------------- #
# set-node
# --------------------------------------------------------------------- #
def _tick_once_saved(firmware: FakeKstx06PlusBus) -> Callable[[str], None]:
    """Once the tool says it saved, every joint heard sends one frame.

    A rebooted joint is then heard at its new address, and one moved to
    another bitrate is not heard at all.
    """
    return _on("Saved.", firmware.tick)


def test_set_node_saves_the_address_and_finds_the_joint_there(
    make_firmware: Callable[[Sequence[int]], FakeKstx06PlusBus],
) -> None:
    """A new joint at 1 becomes 104: typed twice, saved, heard at 104."""
    firmware = make_firmware([1, 101])
    console = ScriptedConsole(
        answers=["104"], on_say=_tick_once_saved(firmware)
    )

    code = _run(["set-node", "--node", "1", "104"], console)

    assert code == 0, f"A saved and found address exits 0, got {code}"
    assert {frame.id for frame in firmware.writes} == {
        arbitration_id(MessageType.COMMAND, 1)
    }, "Every frame must go to joint 1 only"
    assert [bytes(frame.data) for frame in firmware.writes] == [
        _DIAG,
        b"_CANID_\x68",
    ], "Only _DIAG_, then _CANID_ with 104"
    assert "Joint 1 now answers at 104." in console.lines, console.lines
    assert set(firmware.joints) == {101, 104}, "The joint must now be 104"


def test_set_node_needs_the_address_typed_again(
    make_firmware: Callable[[Sequence[int]], FakeKstx06PlusBus],
) -> None:
    """A different answer is no confirmation: nothing is sent."""
    firmware = make_firmware([1, 101])
    console = ScriptedConsole(answers=["105"])

    code = _run(["set-node", "--node", "1", "104"], console)

    assert code == 1, f"An unconfirmed change exits 1, got {code}"
    assert "Not confirmed; nothing was sent." in console.lines, console.lines
    assert firmware.writes == [], "Nothing may be sent, not even _DIAG_"


def test_ctrl_c_at_the_confirmation_sends_nothing(
    make_firmware: Callable[[Sequence[int]], FakeKstx06PlusBus],
) -> None:
    """Ctrl+C at the prompt: one line, exit 1, nothing sent."""
    firmware = make_firmware([1, 101])
    console = ScriptedConsole(answers=[KeyboardInterrupt()])

    code = _run(["set-node", "--node", "1", "104"], console)

    assert code == 1, f"An interrupted change exits 1, got {code}"
    assert console.lines[-1] == "Interrupted.", console.lines
    assert firmware.writes == [], "Nothing may be sent"


def test_set_node_refuses_an_address_already_on_the_bus(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Two nodes at one address would both answer: refused, not asked."""
    console = ScriptedConsole()

    code = _run(["set-node", "--node", "103", "104"], console)

    assert code == 1, f"A taken address exits 1, got {code}"
    assert "Node 104 is already on the bus" in console.text, console.lines
    assert firmware.writes == [], "Nothing may be sent"


def test_set_node_refuses_a_joint_it_does_not_hear(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint not heard is the wrong address or bitrate: nothing is sent."""
    console = ScriptedConsole()

    code = _run(["set-node", "--node", "1", "110"], console)

    assert code == 1, f"A joint not heard exits 1, got {code}"
    assert "Joint 1 is not heard" in console.text, console.lines
    assert firmware.writes == [], "Nothing may be sent"


def test_set_node_to_its_own_address_changes_nothing(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Already there: said, nothing asked or sent, exit 0."""
    console = ScriptedConsole()

    code = _run(["set-node", "--node", "103", "103"], console)

    assert code == 0, f"Nothing to change exits 0, got {code}"
    assert (
        "Joint 103 already has the address 103; nothing to change."
        in console.lines
    ), console.lines
    assert firmware.writes == [], "Nothing may be sent"


def test_set_node_says_when_the_joint_is_not_heard_at_its_new_address(
    make_firmware: Callable[[Sequence[int]], FakeKstx06PlusBus],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saved, but silent at 104: said, with what to do, exit 1."""
    monkeypatch.setattr(commands, "_REBOOT_TIMEOUT_S", _SHORT_TIMEOUT_S)
    firmware = make_firmware([1, 101])
    console = ScriptedConsole(answers=["104"])

    code = _run(["set-node", "--node", "1", "104"], console)

    assert code == 1, f"A joint not heard after saving exits 1, got {code}"
    assert "Joint 1 is not heard at 104" in console.text, console.lines
    assert set(firmware.joints) == {101, 104}, "The address was saved"


def test_a_failed_save_of_the_address_is_said(
    make_firmware: Callable[[Sequence[int]], FakeKstx06PlusBus],
) -> None:
    """_E1_: the joint could not save; it keeps its address."""
    firmware = make_firmware([1, 101])
    firmware.joints[1].save_fails = True
    console = ScriptedConsole(answers=["104"])

    code = _run(["set-node", "--node", "1", "104"], console)

    assert code == 1, f"A failed save exits 1, got {code}"
    assert (
        "could not save the address 104 (_E1_)" in console.text
    ), console.lines
    assert 1 in firmware.joints, "The joint must keep its address"


@pytest.mark.parametrize(
    "argv",
    [
        ["set-node", "--node", "1", "255"],
        ["set-node", "--node", "1", "joint"],
        ["set-node", "104"],
        ["set-bitrate", "--node", "103", "100K"],
        ["set-bitrate", "500K"],
    ],
    ids=["broadcast", "named", "no-node", "100k", "no-bitrate-node"],
)
def test_a_setting_the_tool_will_not_send_is_a_usage_error(
    firmware: FakeKstx06PlusBus, argv: list[str]
) -> None:
    """255, a name, a rate the joints lack, or no joint: exit 2."""
    with pytest.raises(SystemExit) as stopped:
        _run(argv)

    assert stopped.value.code == 2, "argparse's usage error is exit code 2"
    assert not firmware.bus_on, "The bus must not even be opened"


# --------------------------------------------------------------------- #
# set-bitrate
# --------------------------------------------------------------------- #
def test_set_bitrate_warns_then_saves_and_the_joint_goes_quiet(
    firmware: FakeKstx06PlusBus,
) -> None:
    """500K: the warning, typed twice, saved; joint 103 is gone at 1M."""
    console = ScriptedConsole(
        answers=["500k"], on_say=_tick_once_saved(firmware)
    )

    code = _run(["set-bitrate", "--node", "103", "500K"], console)

    assert code == 0, f"A saved bitrate exits 0, got {code}"
    assert (
        "Every node on a CAN bus must share one bitrate" in console.text
    ), console.lines
    assert [
        (parse_arbitration_id(frame.id)[1], bytes(frame.data))
        for frame in firmware.writes
    ] == [
        (103, _DIAG),
        (103, b"_CAN_\x02"),
    ], "Only _DIAG_, then _CAN_ with 500K's code, to joint 103"
    assert (
        "Joint 103 is no longer heard at 1M. Reach it with --bitrate 500K."
        in console.lines
    ), console.lines


def test_set_bitrate_needs_the_rate_typed_again(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A different answer is no confirmation: nothing is sent."""
    console = ScriptedConsole(answers=["250K"])

    code = _run(["set-bitrate", "--node", "103", "500K"], console)

    assert code == 1, f"An unconfirmed change exits 1, got {code}"
    assert "Not confirmed; nothing was sent." in console.lines, console.lines
    assert firmware.writes == [], "Nothing may be sent"


def test_set_bitrate_to_the_buss_own_rate_changes_nothing(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint heard at 1M already runs at 1M: nothing asked or sent."""
    console = ScriptedConsole()

    code = _run(["set-bitrate", "--node", "103", "1M"], console)

    assert code == 0, f"Nothing to change exits 0, got {code}"
    assert (
        "Joint 103 already runs at 1M, the bus's bitrate; nothing to change."
        in console.lines
    ), console.lines
    assert firmware.writes == [], "Nothing may be sent"


def test_set_bitrate_says_when_the_change_did_not_take(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Answered _OK_ but still heard at 1M: said, exit 1."""
    monkeypatch.setattr(
        FakeKstx06PlusBus,
        "_save_bitrate",
        staticmethod(lambda joint, data: Kstx06PlusReply.OK),
    )
    console = ScriptedConsole(
        answers=["500K"], on_say=_tick_once_saved(firmware)
    )

    code = _run(["set-bitrate", "--node", "103", "500K"], console)

    assert code == 1, f"A change that did not take exits 1, got {code}"
    assert (
        "Joint 103 is still heard at 1M: the change did not take."
        in console.lines
    ), console.lines


def test_set_bitrate_refuses_a_joint_it_does_not_hear(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint not heard is the wrong address or bitrate: nothing is sent."""
    console = ScriptedConsole()

    code = _run(["set-bitrate", "--node", "1", "500K"], console)

    assert code == 1, f"A joint not heard exits 1, got {code}"
    assert "Joint 1 is not heard" in console.text, console.lines
    assert firmware.writes == [], "Nothing may be sent"


# --------------------------------------------------------------------- #
# The foil's frame
# --------------------------------------------------------------------- #
def test_move_turns_an_even_joint_the_other_way_on_the_wire(
    firmware: FakeKstx06PlusBus,
) -> None:
    """+2.5 deg in the foil's frame is -2.5 deg on joint 102's own sensor.

    The tool counts angles as a run does: odd joints +1, even joints -1.
    """
    console = ScriptedConsole(answers=[""])

    code = _run(["move", "--node", "102", "--angle", "2.5"], console)

    assert code == 0, f"A move that settled exits 0, got {code}"
    assert (
        -2.5 in firmware.setpoints[102]
    ), "Joint 102 must be sent -2.5 deg on the wire"
    assert (
        2.5 not in firmware.setpoints[102]
    ), "Joint 102 must never be sent its own +2.5 deg"
    assert (
        "Joint 102 settled at +2.500 deg (error +0.000 deg)" in console.text
    ), f"The settle must be said in the foil's frame: {console.lines}"


def test_the_self_test_turns_every_joint_the_same_way_in_the_foils_frame(
    firmware: FakeKstx06PlusBus,
) -> None:
    """+1 deg is +1 deg on joint 101's sensor and -1 deg on joint 102's."""
    console = ScriptedConsole()

    code = _run(
        ["test", "--node", "101", "--node", "102", "--angle", "1"], console
    )

    assert code == 0, f"Both joints passing exits 0, got {code}"
    assert 1.0 in firmware.setpoints[101], "Joint 101 is sent +1 deg"
    assert -1.0 in firmware.setpoints[102], "Joint 102 is sent -1 deg"
    for node in (101, 102):
        (row,) = _rows(console, node)
        assert row[1:3] == ["+1.000", "yes"], f"{node} in the foil frame: {row}"


def test_watch_shows_the_foils_frame(firmware: FakeKstx06PlusBus) -> None:
    """Joint 102 at +1.5 deg on its own sensor is -1.5 deg on the foil."""
    firmware.joints[101].angle_deg = 1.5
    firmware.joints[102].angle_deg = 1.5
    console = ScriptedConsole()

    _run(
        ["watch", "--seconds", "0.2", "--node", "101", "--node", "102"], console
    )

    assert console.line_for("101: ").startswith(
        "101: 1 angle, mean +1.500 deg"
    ), console.lines
    assert console.line_for("102: ").startswith(
        "102: 1 angle, mean -1.500 deg"
    ), console.lines


def test_scan_shows_the_foils_frame(firmware: FakeKstx06PlusBus) -> None:
    """A joint's latest angle is in the foil's frame; 0 deg is never -0."""
    firmware.joints[102].angle_deg = 0.5
    console = ScriptedConsole()

    _run(["scan", "--seconds", "0.2"], console)

    assert "-0.500 deg" in console.line_for("102 "), console.lines
    assert "+0.000 deg" in console.line_for("104 "), console.lines

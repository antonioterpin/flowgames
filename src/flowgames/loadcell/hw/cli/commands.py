"""The load cell operator tool's commands.

Each command takes the parsed arguments and a :class:`Session` (the open
load cell, the console, and the log of readings) and returns the tool's
exit code: 0 on success, 1 when the node refuses. A node that stays silent,
or a latched fault, raises ``RuntimeError``, which the entry point turns
into one line and exit code 1.
"""

from __future__ import annotations

import argparse
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from flowgames.can import CanBitrate
from flowgames.loadcell.hw.can_load_cell import CanLoadCell
from flowgames.loadcell.hw.protocol import (
    CALIBRATION_ERROR_TEXT,
    CALIBRATION_STAGE_TEXT,
    CalibrationError,
    CalibrationStage,
    LoadCellAbortCommand,
    LoadCellBitrateCommand,
    LoadCellCalibrateCommand,
    LoadCellConfirmCommand,
    LoadCellDragSignCommand,
    LoadCellLiftSignCommand,
    LoadCellNodeAddressCommand,
    LoadCellReply,
)

SIGN_CHOICES = ("normal", "negated")

# The node's bitrate codes (``_CAN_``), by name.
_BITRATE_NAMES = {0: "125K", 1: "250K", 2: "500K", 3: "1M"}

# The bits of ``negate_rows``, as the firmware sets them.
_NEGATE_LIFT_BIT = 0x01
_NEGATE_DRAG_BIT = 0x02

# What a refusal of a saved setting means.
_REFUSALS = {
    LoadCellReply.E1: "a calibration is running, or the save failed",
    LoadCellReply.E2: "the node rejected the value",
}

# The node's dump gives the inverse matrix in grams per ADC count x1000,
# truncated to whole numbers (``%ld``): the real entries, about 0.001 g per
# count, mostly come out as 0. The tool shows them as sent, with this label,
# rather than pretend to more.
_MATRIX_KEYS = ("inv_ll_milli", "inv_ld_milli", "inv_dl_milli", "inv_dd_milli")
_MATRIX_UNITS = "(x1000 g per ADC count, truncated by the node)"

# How often ``watch`` shows the latest reading while it collects.
_WATCH_REPORT_PERIOD_S = 1.0

# How long a calibration may go without a push between two stages the node
# runs on its own (a tare, a sample burst, the save) before the tool gives
# up on it. A prompt waits for the operator instead; the node itself gives
# up on a prompt after 300 s.
_STAGE_TIMEOUT_S = 10.0

# How long ``set-node`` waits to hear the node at its new address: it saves
# the address, then reboots.
_REBOOT_TIMEOUT_S = 5.0

# The stages a calibration shows, numbered: TARE_LIFT is 1 of 10.
_STAGE_COUNT = len(CalibrationStage) - 1

_PROMPT = (
    "       Enter to confirm, r + Enter to refresh the reading, a + Enter "
    "to abort: "
)


class Console(Protocol):
    """Where the tool talks to the operator and asks them things."""

    def say(self, text: str) -> None:
        """Show one line."""

    def ask(self, prompt: str) -> str:
        """Ask, and return the typed answer."""
        ...


class Terminal:
    """The console of a person at the setup."""

    def say(self, text: str) -> None:
        """Print one line at once."""
        print(text, flush=True)

    def ask(self, prompt: str) -> str:
        """Prompt and read one typed line."""
        return input(prompt)


class ReadingLog:
    """Readings handed on by the driver's read thread, kept for ``watch``."""

    def __init__(self) -> None:
        """Start empty."""
        self._lock = threading.Lock()
        self._readings: list[np.ndarray] = []

    def add(self, reading: np.ndarray) -> None:
        """Keep a reading; called on the driver's read thread."""
        with self._lock:
            self._readings.append(np.array(reading, dtype=float))

    def take(self) -> list[np.ndarray]:
        """Hand over every reading kept so far, and start again empty.

        Returns:
            The readings, oldest first.
        """
        with self._lock:
            readings, self._readings = self._readings, []
        return readings

    def latest(self) -> np.ndarray | None:
        """The newest reading kept, without taking it.

        Returns:
            ``[lift, drag]``, or None when none is kept.
        """
        with self._lock:
            return self._readings[-1].copy() if self._readings else None


@dataclass
class Session:
    """What a command works with.

    Attributes:
        load_cell: The open load cell, with the operator lock.
        console: Where to talk to the operator.
        readings: Every reading the driver hands on.
        open_node: Opens the load cell at another address, with a startup
            timeout, on the same channel and with the operator lock; close
            ``load_cell`` first, since the lock admits one tool at a time.
    """

    load_cell: CanLoadCell
    console: Console
    readings: ReadingLog
    open_node: Callable[[int, float], CanLoadCell]


# ---------------------------------------------------------------------- #
# Decoding the settings
# ---------------------------------------------------------------------- #
def describe_signs(parameters: dict[str, str]) -> str:
    """Say each channel's sign from a parameter dump.

    Args:
        parameters: The node's settings, as ``read_parameters`` gives them.

    Returns:
        For example ``"lift normal, drag negated"``.
    """
    rows = int(parameters.get("negate_rows", "0"))
    lift = "negated" if rows & _NEGATE_LIFT_BIT else "normal"
    drag = "negated" if rows & _NEGATE_DRAG_BIT else "normal"
    return f"lift {lift}, drag {drag}"


def describe_parameters(parameters: dict[str, str]) -> list[str]:
    """Turn a parameter dump into lines a person can read.

    Args:
        parameters: The node's settings, as ``read_parameters`` gives them.

    Returns:
        One line per setting; any key the tool does not know is shown as
        the node sent it.
    """
    known = dict(parameters)
    lines: list[str] = []
    if "can_addr" in known:
        address = int(known.pop("can_addr"), 16)
        lines.append(f"CAN address:    0x{address:02X} ({address})")
    if "can_bitrate" in known:
        code = int(known.pop("can_bitrate"))
        lines.append(
            f"CAN bitrate:    {_BITRATE_NAMES.get(code, f'code {code}')}"
        )
    if all(key in known for key in _MATRIX_KEYS):
        matrix = _describe_matrix([known.pop(key) for key in _MATRIX_KEYS])
        lines.append(f"Inverse matrix: {matrix}")
    if "negate_rows" in known:
        lines.append(f"Signs:          {describe_signs(known)}")
        known.pop("negate_rows")
    if "cal_mass_milli" in known:
        mass_g = int(known.pop("cal_mass_milli")) / 1000
        lines.append(
            "Proof mass:     never calibrated"
            if mass_g == 0
            else f"Proof mass:     {mass_g:g} g, at the last calibration"
        )
    if "gain_idx" in known and "rate_idx" in known:
        lines.append(
            f"Amplifier:      gain index {known.pop('gain_idx')}, rate index "
            f"{known.pop('rate_idx')}"
        )
    if "raw_mode" in known:
        lines.append(
            f"Raw mode:       {'on' if known.pop('raw_mode') != '0' else 'off'}"
        )
    lines.extend(f"{key}: {value}" for key, value in known.items())
    return lines


# ---------------------------------------------------------------------- #
# Commands
# ---------------------------------------------------------------------- #
def cmd_tare(args: argparse.Namespace, session: Session) -> int:
    """Tare, and say so once the new zero has settled.

    Returns:
        0; a refusal or silence raises.
    """
    del args
    session.load_cell.tare()
    session.console.say(
        f"Tared: load cell node {session.load_cell.node} answered Ack, and "
        "the new zero has settled."
    )
    return 0


def cmd_signs(args: argparse.Namespace, session: Session) -> int:
    """Show the channels' signs, then set the ones asked for.

    Returns:
        0, or 1 if the node refuses a change.
    """
    load_cell, console = session.load_cell, session.console
    console.say(f"Signs: {describe_signs(load_cell.read_parameters())}")
    changes = [
        (LoadCellLiftSignCommand, "_LN_", args.lift),
        (LoadCellDragSignCommand, "_DN_", args.drag),
    ]
    if all(choice is None for _, _, choice in changes):
        return 0
    for command, tag, choice in changes:
        if choice is None:
            continue
        reply = load_cell.send(command(negated=choice == "negated"))
        if reply is not LoadCellReply.OK:
            return _refused(console, tag, reply)
    console.say(f"Signs now: {describe_signs(load_cell.read_parameters())}")
    return 0


def cmd_params(args: argparse.Namespace, session: Session) -> int:
    """Print every saved setting, decoded.

    Returns:
        0; silence raises.
    """
    del args
    for line in describe_parameters(session.load_cell.read_parameters()):
        session.console.say(line)
    return 0


def cmd_watch(args: argparse.Namespace, session: Session) -> int:
    """Show live readings, then each channel's mean and spread.

    For the setup checks: the sign of a known mass, and the noise with the
    flow off and on. A channel the node sends as NaN is counted out.

    Ctrl+C stops it early, with the numbers of what arrived so far.

    Returns:
        0, or 1 if no reading arrived while watching.
    """
    console, seconds = session.console, args.seconds
    session.readings.take()  # only what arrives from now on
    console.say(
        f"Watching load cell node {session.load_cell.node} for {seconds:g} s..."
    )
    start = time.monotonic()
    next_report = start + _WATCH_REPORT_PERIOD_S
    try:
        while (now := time.monotonic()) < start + seconds:
            if now >= next_report:
                latest = session.readings.latest()
                if latest is not None:
                    console.say(
                        f"  lift {latest[0]:.1f} mN, drag {latest[1]:.1f} mN"
                    )
                next_report += _WATCH_REPORT_PERIOD_S
            time.sleep(0.02)
    except KeyboardInterrupt:
        seconds = time.monotonic() - start
        console.say(f"Stopped early after {seconds:.1f} s.")
    readings = session.readings.take()
    if not readings:
        console.say(
            "No reading arrived while watching: is the node still powered "
            "and on the bus?"
        )
        return 1
    console.say(f"{len(readings)} readings in {seconds:g} s.")
    values = np.array(readings)
    for index, name in ((0, "lift"), (1, "drag")):
        _summarize(console, name, values[:, index])
    return 0


def _summarize(console: Console, name: str, values: np.ndarray) -> None:
    """Say one channel's mean, sample std and range, NaN left out."""
    good = values[np.isfinite(values)]
    stale = values.size - good.size
    if good.size == 0:
        console.say(f"{name}: every reading was stale (NaN).")
        return
    std = float(good.std(ddof=1)) if good.size > 1 else 0.0
    console.say(
        f"{name}: mean {good.mean():.3f} mN, std {std:.3f} mN, "
        f"min {good.min():.3f} mN, max {good.max():.3f} mN"
    )
    if stale:
        noun = "reading was" if stale == 1 else "readings were"
        console.say(f"{stale} {name} {noun} stale (NaN) and left out.")


def cmd_calibrate(args: argparse.Namespace, session: Session) -> int:
    """Run the guided calibration, prompting at each step that needs you.

    Each stage is shown in the hydrofoil ``can_ui``'s words. At the three
    prompts the live reading is shown, and Enter confirms, ``r`` shows the
    reading again, and ``a`` or Ctrl+C abandons the sequence (``_LDX_``),
    which leaves the saved calibration as it was.

    Returns:
        0 once the node has saved the new calibration, which is read back
        and shown; 1 when it is refused, fails, is aborted or goes quiet.
    """
    load_cell, console = session.load_cell, session.console
    mass_g = args.proof_mass
    console.say(
        f"Calibrating load cell node {load_cell.node} with a {mass_g:g} g "
        "proof mass. Type a + Enter at any prompt to abort."
    )
    reply = load_cell.send(LoadCellCalibrateCommand(proof_mass_g=mass_g))
    if reply is LoadCellReply.E2:
        console.say(f"The node rejected the proof mass ({mass_g:g} g).")
        return 1
    if reply is not LoadCellReply.OK:
        console.say(
            "A calibration is already in progress on the node: wait for it "
            "to give up (300 s) or power-cycle the node, then try again."
        )
        return 1
    try:
        return _follow_calibration(session)
    except KeyboardInterrupt:
        load_cell.send(LoadCellAbortCommand())
        console.say(CALIBRATION_ERROR_TEXT[CalibrationError.ABORTED_BY_HOST])
        return 1


def _follow_calibration(session: Session) -> int:
    """Show each pushed stage, and prompt at the ones that wait for you.

    Returns:
        The calibration's exit code.
    """
    load_cell, console = session.load_cell, session.console
    while True:
        try:
            status = load_cell.next_calibration_status(_STAGE_TIMEOUT_S)
        except ValueError as exc:
            load_cell.send(LoadCellAbortCommand())
            console.say(
                f"{exc} The tool cannot follow this sequence, so it was "
                "abandoned rather than prompt you through it."
            )
            return 1
        if status is None:
            load_cell.send(LoadCellAbortCommand())
            console.say(
                f"The node went quiet for {_STAGE_TIMEOUT_S:g} s during the "
                "calibration, so the sequence was abandoned."
            )
            return 1
        stage, error = status
        if stage is CalibrationStage.ERROR:
            reason = CALIBRATION_ERROR_TEXT[error] if error is not None else ""
            console.say(f"{CALIBRATION_STAGE_TEXT[stage]} {reason}".strip())
            return 1
        console.say(
            f"[{stage + 1}/{_STAGE_COUNT}] {CALIBRATION_STAGE_TEXT[stage]}"
        )
        if stage is CalibrationStage.DONE:
            _show_new_calibration(session)
            return 0
        if not stage.waits_for_operator:
            continue
        if not _operator_confirms(session):
            load_cell.send(LoadCellAbortCommand())
            console.say(
                CALIBRATION_ERROR_TEXT[CalibrationError.ABORTED_BY_HOST]
            )
            return 1
        reply = load_cell.send(LoadCellConfirmCommand())
        if reply is not LoadCellReply.OK:
            load_cell.send(LoadCellAbortCommand())
            console.say(
                f"The node refused _LDA_ ({reply.value.decode()}), so the "
                "sequence was abandoned."
            )
            return 1


def _operator_confirms(session: Session) -> bool:
    """Show the live reading and wait for Enter, r or a.

    Returns:
        True on Enter, False on a.
    """
    load_cell, console = session.load_cell, session.console
    while True:
        lift, drag = load_cell.read()
        if np.isfinite([lift, drag]).all():
            console.say(f"       now: lift {lift:.1f} mN, drag {drag:.1f} mN")
        else:
            console.say("       now: no fresh reading")
        answer = console.ask(_PROMPT).strip().lower()
        if answer == "":
            return True
        if answer == "a":
            return False
        if answer != "r":
            console.say("       Press Enter, or type r or a.")


def _show_new_calibration(session: Session) -> None:
    """Read back and show the matrix and proof mass the node now applies."""
    parameters = session.load_cell.read_parameters()
    matrix = _describe_matrix([parameters[key] for key in _MATRIX_KEYS])
    mass_g = int(parameters["cal_mass_milli"]) / 1000
    session.console.say(
        f"New inverse matrix: {matrix}, proof mass {mass_g:g} g."
    )


def _describe_matrix(entries: list[str]) -> str:
    """Show the inverse matrix's four dump entries as the node sent them.

    Returns:
        For example ``"[[0, 0], [0, 0]] (x1000 g per ADC count, ...)"``.
    """
    ll, ld, dl, dd = entries
    return f"[[{ll}, {ld}], [{dl}, {dd}]] {_MATRIX_UNITS}"


def _confirmed(console: Console, expected: str) -> bool:
    """Ask for ``expected`` to be typed again; Ctrl+C cancels.

    Returns:
        Whether the answer matches, ignoring case and spaces around it.
    """
    try:
        answer = console.ask(
            f"Type {expected} to confirm, anything else to cancel: "
        )
    except (KeyboardInterrupt, EOFError):
        return False
    return answer.strip().upper() == expected.upper()


def _refused(console: Console, tag: str, reply: LoadCellReply) -> int:
    """Say that the node refused a setting, and why it might have.

    Returns:
        1, the exit code of a refusal.
    """
    console.say(
        f"The node refused {tag} ({reply.value.decode()}): "
        f"{_REFUSALS[reply]}."
    )
    return 1


def cmd_set_node(args: argparse.Namespace, session: Session) -> int:
    """Save a new node address, then check the node answers there.

    Returns:
        0 once the node is heard at its new address; 1 when cancelled,
        refused, or not heard there.
    """
    load_cell, console = session.load_cell, session.console
    old, new = load_cell.node, args.address
    if new == old:
        console.say(f"Load cell node {old} is already at that address.")
        return 0
    console.say(
        f"Load cell node {old} will save address {new} and reboot at it. "
        f"Every config that names the load cell must then use node {new}."
    )
    if not _confirmed(console, str(new)):
        console.say("Cancelled: nothing was sent.")
        return 1
    reply = load_cell.send(LoadCellNodeAddressCommand(address=new))
    if reply is not LoadCellReply.OK:
        return _refused(console, "_CANID_", reply)
    load_cell.close()  # free the lock for the check at the new address
    try:
        renamed = session.open_node(new, _REBOOT_TIMEOUT_S)
    except RuntimeError:
        console.say(
            f"The node saved address {new} but did not answer at address "
            f"{new} within {_REBOOT_TIMEOUT_S:g} s. Check its power, then "
            f"try --node {new} params."
        )
        return 1
    renamed.close()
    console.say(f"Load cell node {new} answers at address {new}.")
    return 0


def cmd_set_bitrate(args: argparse.Namespace, session: Session) -> int:
    """Save a new bitrate, after a warning that the whole bus must match.

    The node reboots onto it at once, so it is then heard only by a tool
    or run that opens the bus at that bitrate.

    Returns:
        0 once saved; 1 when cancelled or refused.
    """
    load_cell, console = session.load_cell, session.console
    rate, node = args.rate, load_cell.node
    if rate == args.bitrate:
        console.say(f"Load cell node {node} already runs at {rate}.")
        return 0
    console.say(
        "Every node on a CAN bus must use the same bitrate, and the joints "
        f"run at 1M. Load cell node {node} will save {rate} and reboot onto "
        f"it; from then on it is heard only at --bitrate {rate}."
    )
    if not _confirmed(console, rate):
        console.say("Cancelled: nothing was sent.")
        return 1
    reply = load_cell.send(LoadCellBitrateCommand(bitrate=CanBitrate(rate)))
    if reply is not LoadCellReply.OK:
        return _refused(console, "_CAN_", reply)
    console.say(
        f"Load cell node {node} saved {rate} and is rebooting onto it. To "
        f"reach it again: python -m flowgames.loadcell.hw.cli --bitrate "
        f"{rate} --node {node} params"
    )
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace, Session], int]] = {
    "tare": cmd_tare,
    "signs": cmd_signs,
    "params": cmd_params,
    "watch": cmd_watch,
    "calibrate": cmd_calibrate,
    "set-node": cmd_set_node,
    "set-bitrate": cmd_set_bitrate,
}

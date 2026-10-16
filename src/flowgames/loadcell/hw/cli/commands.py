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

from flowgames.loadcell.hw.can_load_cell import CanLoadCell
from flowgames.loadcell.hw.protocol import (
    LoadCellDragSignCommand,
    LoadCellLiftSignCommand,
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

# How often ``watch`` shows the latest reading while it collects.
_WATCH_REPORT_PERIOD_S = 1.0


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
    """

    load_cell: CanLoadCell
    console: Console
    readings: ReadingLog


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
    matrix_keys = (
        "inv_ll_milli",
        "inv_ld_milli",
        "inv_dl_milli",
        "inv_dd_milli",
    )
    if all(key in known for key in matrix_keys):
        ll, ld, dl, dd = (int(known.pop(key)) / 1000 for key in matrix_keys)
        lines.append(
            f"Inverse matrix: [[{ll:.3f}, {ld:.3f}], [{dl:.3f}, {dd:.3f}]]"
        )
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
            console.say(
                f"The node refused {tag} ({reply.value.decode()}): "
                f"{_REFUSALS[reply]}."
            )
            return 1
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
    while (now := time.monotonic()) < start + seconds:
        if now >= next_report:
            latest = session.readings.latest()
            if latest is not None:
                console.say(
                    f"  lift {latest[0]:.1f} mN, drag {latest[1]:.1f} mN"
                )
            next_report += _WATCH_REPORT_PERIOD_S
        time.sleep(0.02)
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


COMMANDS: dict[str, Callable[[argparse.Namespace, Session], int]] = {
    "tare": cmd_tare,
    "signs": cmd_signs,
    "params": cmd_params,
    "watch": cmd_watch,
}

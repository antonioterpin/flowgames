"""Argument parsing and entry point of the load cell's operator tool."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

import goggles as gg

from flowgames.can import CanBitrate
from flowgames.loadcell.can.hw.load_cell import CanLoadCell
from flowgames.loadcell.can.protocol import BROADCAST_ADDRESS, MIN_PROOF_MASS_G
from flowgames.logging import attach_console

from .commands import (
    COMMANDS,
    SIGN_CHOICES,
    Console,
    ReadingLog,
    Session,
    Terminal,
)

# How long the tool waits for the node's first reading when it opens it.
_STARTUP_TIMEOUT_S = 2.0

# The bitrates the load cell's firmware runs at.
_NODE_BITRATES = ("125K", "250K", "500K", "1M")


def _positive_seconds(value: str) -> float:
    """Parse a duration that must be a positive number of seconds.

    Raises:
        argparse.ArgumentTypeError: If it is not.
    """
    try:
        seconds = float(value)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError(
            f"must be a positive number of seconds, got {value!r}"
        )
    return seconds


def _proof_mass_g(value: str) -> float:
    """Parse a proof mass in grams, at least what the node accepts.

    Raises:
        argparse.ArgumentTypeError: If it is not a number of grams the
            node would take.
    """
    try:
        grams = float(value)
    except ValueError:
        grams = math.nan
    if not math.isfinite(grams) or grams < MIN_PROOF_MASS_G:
        raise argparse.ArgumentTypeError(
            f"must be the proof mass in grams, at least {MIN_PROOF_MASS_G} g, "
            f"got {value!r}"
        )
    return grams


def _node_address(value: str) -> int:
    """Parse a node address: one byte, but never the broadcast address.

    Raises:
        argparse.ArgumentTypeError: If it is not 0 to 254.
    """
    try:
        address = int(value)
    except ValueError:
        address = -1
    if not 0 <= address < BROADCAST_ADDRESS:
        raise argparse.ArgumentTypeError(
            f"must be a node address, 0 to 254 (255 is broadcast), got "
            f"{value!r}"
        )
    return address


def build_parser() -> argparse.ArgumentParser:
    """Build the tool's argument parser.

    Returns:
        The parser, with one subcommand per job.
    """
    parser = argparse.ArgumentParser(
        prog="python -m flowgames.loadcell.can.hw.cli",
        description=(
            "Operator tool for the lift/drag load cell on the CAN bus. "
            "Refused while a FlowGames run uses the bus."
        ),
    )
    parser.add_argument(
        "--channel", type=int, default=0, help="Kvaser channel (default: 0)"
    )
    parser.add_argument(
        "--bitrate",
        choices=_NODE_BITRATES,
        default="1M",
        help="Bus bitrate to open the channel at (default: 1M)",
    )
    parser.add_argument(
        "--node",
        type=int,
        default=108,
        help="The load cell's node address (default: 108; a new node: 1)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "tare",
        help="Zero both channels on their present load (flow off, settled)",
    )

    signs = sub.add_parser(
        "signs", help="Show the channels' signs, or set them"
    )
    signs.add_argument("--lift", choices=SIGN_CHOICES, help="Lift's sign")
    signs.add_argument("--drag", choices=SIGN_CHOICES, help="Drag's sign")

    sub.add_parser("params", help="Print every saved setting, decoded")

    calibrate = sub.add_parser(
        "calibrate",
        help=(
            "The guided calibration: hang the proof mass on lift, remove it, "
            "hang it on drag, confirming each with Enter"
        ),
    )
    calibrate.add_argument(
        "--proof-mass",
        type=_proof_mass_g,
        required=True,
        help="Your proof mass, in grams (no default)",
    )

    set_node = sub.add_parser(
        "set-node",
        help="Save a new node address; the node reboots at it",
    )
    set_node.add_argument(
        "address", type=_node_address, help="The new address, 0 to 254"
    )

    set_bitrate = sub.add_parser(
        "set-bitrate",
        help="Save a new bitrate; the node reboots onto it",
    )
    set_bitrate.add_argument(
        "rate",
        type=str.upper,
        choices=_NODE_BITRATES,
        help="The new bitrate; every node on the bus must match",
    )

    watch = sub.add_parser(
        "watch", help="Print live lift and drag, then each one's mean and std"
    )
    watch.add_argument(
        "--seconds",
        type=_positive_seconds,
        default=10.0,
        help="How long to watch (default: 10)",
    )
    return parser


def main(
    argv: Sequence[str] | None = None, console: Console | None = None
) -> int:
    """Entry point: run one command on the load cell.

    Args:
        argv: The arguments, without the program name; the command line's
            when None.
        console: Where the tool talks and asks; the terminal when None.

    Returns:
        0 on success, 1 when the bus is busy, the node is silent or
        refuses, and 2 (from argparse) for a usage error.
    """
    args = build_parser().parse_args(argv)
    console = console if console is not None else Terminal()
    attach_console()
    try:
        return _run(args, console)
    finally:
        gg.finish()


def _run(args: argparse.Namespace, console: Console) -> int:
    """Open the node with the operator lock, run the command, close it.

    Returns:
        The command's exit code, or 1 with the reason said.
    """
    readings = ReadingLog()

    def open_node(node: int, startup_timeout_s: float) -> CanLoadCell:
        """Open the load cell at ``node`` with the operator lock."""
        return CanLoadCell(
            channel=args.channel,
            bitrate=CanBitrate(args.bitrate),
            node=node,
            startup_timeout_s=startup_timeout_s,
            on_reading=readings.add,
            lock_role="operator",
        )

    try:
        load_cell = open_node(args.node, _STARTUP_TIMEOUT_S)
    except (RuntimeError, ImportError) as exc:
        console.say(str(exc))
        return 1
    except KeyboardInterrupt:
        console.say("Interrupted.")
        return 1
    try:
        session = Session(
            load_cell=load_cell,
            console=console,
            readings=readings,
            open_node=open_node,
        )
        return COMMANDS[args.command](args, session)
    except RuntimeError as exc:
        console.say(str(exc))
        return 1
    except KeyboardInterrupt:
        console.say("Interrupted.")
        return 1
    finally:
        load_cell.close()

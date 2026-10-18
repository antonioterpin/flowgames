"""Argument parsing and entry point of the KSTX06plus joints' operator tool."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

import goggles as gg

from flowgames.actuation.hw.kstx06plus.protocol import BROADCAST_ADDRESS
from flowgames.can import CanBitrate
from flowgames.logging import attach_console

from .bus import JointBus
from .commands import COMMANDS, Console, Session, Terminal

# The joints a command acts on without --node: the foil's seven.
JOINT_NODES = (101, 102, 103, 104, 105, 106, 107)

# How long a joint has to answer a command, or to finish its dump.
_REPLY_TIMEOUT_S = 1.0

# The bitrates the joints' firmware runs at.
_JOINT_BITRATES = ("125K", "250K", "500K", "1M")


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


def _add_nodes(parser: argparse.ArgumentParser) -> None:
    """Give a command the --node option, repeatable."""
    parser.add_argument(
        "--node",
        type=_node_address,
        action="append",
        dest="nodes",
        help="A joint's node address; repeat for several (default: 101 to 107)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the tool's argument parser.

    Returns:
        The parser, with one subcommand per job.
    """
    parser = argparse.ArgumentParser(
        prog="python -m flowgames.actuation.hw.kstx06plus.cli",
        description=(
            "Operator tool for the KSTX06plus joints on the CAN bus. "
            "Refused while a FlowGames run uses the bus."
        ),
    )
    parser.add_argument(
        "--channel", type=int, default=0, help="Kvaser channel (default: 0)"
    )
    parser.add_argument(
        "--bitrate",
        type=str.upper,
        choices=_JOINT_BITRATES,
        default="1M",
        help="Bus bitrate to open the channel at (default: 1M)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser(
        "scan",
        help="List every node heard and what it sends; sends nothing",
    )
    scan.add_argument(
        "--seconds",
        type=_positive_seconds,
        default=1.0,
        help="How long to listen (default: 1)",
    )

    watch = sub.add_parser(
        "watch",
        help="Print the joints' live angles, then each one's mean and std",
    )
    watch.add_argument(
        "--seconds",
        type=_positive_seconds,
        default=10.0,
        help="How long to watch (default: 10)",
    )
    _add_nodes(watch)

    params = sub.add_parser(
        "params", help="Print each joint's saved settings, decoded"
    )
    _add_nodes(params)

    release = sub.add_parser(
        "release",
        help="Send _DIAG_ to each joint: motor braked, setpoints ignored",
    )
    _add_nodes(release)
    return parser


def main(
    argv: Sequence[str] | None = None, console: Console | None = None
) -> int:
    """Entry point: run one command on the joints.

    Args:
        argv: The arguments, without the program name; the command line's
            when None.
        console: Where the tool talks and asks; the terminal when None.

    Returns:
        0 on success, 1 when the bus is busy, a joint is missing, silent or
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
    """Open the bus with the operator lock, run the command, close it.

    Returns:
        The command's exit code, or 1 with the reason said.
    """
    joints = tuple(getattr(args, "nodes", None) or JOINT_NODES)
    try:
        bus = JointBus(
            channel=args.channel,
            bitrate=CanBitrate(args.bitrate),
            reply_timeout_s=_REPLY_TIMEOUT_S,
        )
        with bus:
            session = Session(bus=bus, console=console, joints=joints)
            return COMMANDS[args.command](args, session)
    except (RuntimeError, ImportError) as exc:
        console.say(str(exc))
        return 1
    except KeyboardInterrupt:
        console.say("Interrupted.")
        return 1

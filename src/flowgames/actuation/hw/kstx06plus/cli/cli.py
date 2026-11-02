"""Argument parsing and entry point of the KSTX06plus joints' operator tool."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

import goggles as gg

from flowgames.actuation.hw.kstx06plus.actuator import ActuatorKstx06Plus
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    JOINT_ANGLE_DEFAULT_DEG,
    JOINT_ANGLE_LIMIT_DEG,
    JOINT_MOUNTING_SIGNS,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.hw.kstx06plus.protocol import BROADCAST_ADDRESS
from flowgames.can import CanBitrate
from flowgames.logging import attach_console

from . import motion
from .bus import JointBus
from .commands import COMMANDS, Console, Session, Terminal

# The joints a command acts on without --node: the foil's seven.
JOINT_NODES = FOIL_JOINT_NODES

# How long a joint has to answer a command, or to finish its dump.
_REPLY_TIMEOUT_S = 1.0

# How long the driver waits for each joint's first angle, and for each
# answer while it activates them.
_STARTUP_TIMEOUT_S = 2.0

# How long the driver gives the joints to return to 0 deg.
_NEUTRAL_TIMEOUT_S = 2.0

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


def _positive_degrees(value: str) -> float:
    """Parse a tolerance that must be a positive number of degrees.

    Raises:
        argparse.ArgumentTypeError: If it is not.
    """
    try:
        degrees = float(value)
    except ValueError:
        degrees = math.nan
    if not math.isfinite(degrees) or degrees <= 0:
        raise argparse.ArgumentTypeError(
            f"must be a positive number of degrees, got {value!r}"
        )
    return degrees


def _test_angle(value: str) -> float:
    """Parse the self-test's angle: a size above 0, at most the limit.

    Raises:
        argparse.ArgumentTypeError: If nonpositive or above the travel limit.
    """
    try:
        angle = float(value)
    except ValueError:
        angle = math.nan
    if not 0 < angle <= JOINT_ANGLE_LIMIT_DEG:
        raise argparse.ArgumentTypeError(
            f"must be how far to go each way, in degrees, above 0 and at most "
            f"{JOINT_ANGLE_LIMIT_DEG:g}, got {value!r}"
        )
    return angle


def _joint_angle(value: str) -> float:
    """Parse an angle a joint may be sent to: within the FlowGames limit.

    Raises:
        argparse.ArgumentTypeError: If it exceeds the joint travel limit.
    """
    try:
        angle = float(value)
    except ValueError:
        angle = math.nan
    if not abs(angle) <= JOINT_ANGLE_LIMIT_DEG:
        raise argparse.ArgumentTypeError(
            f"must be an angle in degrees within +/-{JOINT_ANGLE_LIMIT_DEG:g}, "
            f"got {value!r}"
        )
    return angle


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

    set_node = sub.add_parser(
        "set-node",
        help="Save a new node address on one joint; it reboots at it",
    )
    set_node.add_argument(
        "--node",
        type=_node_address,
        required=True,
        help="The joint's present address (a new joint answers at 1)",
    )
    set_node.add_argument(
        "address", type=_node_address, help="Its new address, 0 to 254"
    )

    set_bitrate = sub.add_parser(
        "set-bitrate",
        help="Save a new bitrate on one joint; it reboots onto it",
    )
    set_bitrate.add_argument(
        "--node", type=_node_address, required=True, help="The joint's address"
    )
    set_bitrate.add_argument(
        "rate",
        type=str.upper,
        choices=_JOINT_BITRATES,
        help="Its new bitrate; every node on the bus must match",
    )

    move = sub.add_parser(
        "move",
        help=(
            "Move one joint to an angle, the others holding where they stand; "
            "hold it until Enter, then return every joint to 0 deg"
        ),
    )
    move.add_argument(
        "--node",
        type=int,
        choices=JOINT_NODES,
        required=True,
        help="The joint to move",
    )
    move.add_argument(
        "--angle",
        type=_joint_angle,
        required=True,
        help=f"Geometric angle within +/-{JOINT_ANGLE_LIMIT_DEG:g} deg",
    )
    move.add_argument(
        "--tolerance",
        type=_positive_degrees,
        default=0.2,
        help="How close counts as settled, in degrees (default: %(default)s)",
    )
    move.add_argument(
        "--timeout",
        type=_positive_seconds,
        default=5.0,
        help="How long it has to settle, in seconds (default: %(default)s)",
    )
    move.add_argument(
        "--stay",
        action="store_true",
        help="Once settled, brake every joint where it is instead",
    )

    sub.add_parser(
        "neutral", help="Return every joint to 0 deg, then brake them"
    )

    test = sub.add_parser(
        "test",
        help=(
            "Self-test: each joint in turn to the angle and back to 0 deg, "
            "checking it settles each time"
        ),
    )
    test.add_argument(
        "--angle",
        type=_test_angle,
        default=JOINT_ANGLE_DEFAULT_DEG,
        help="How far to send each joint, in degrees (default: %(default)s)",
    )
    test.add_argument(
        "--tolerance",
        type=_positive_degrees,
        default=0.2,
        help="How close counts as settled, in degrees (default: %(default)s)",
    )
    test.add_argument(
        "--timeout",
        type=_positive_seconds,
        default=5.0,
        help="Settling timeout per joint, in seconds (default: %(default)s)",
    )
    test.add_argument(
        "--both-directions",
        action="store_true",
        help="Test the negative angle too",
    )
    test.add_argument(
        "--node",
        type=int,
        choices=JOINT_NODES,
        action="append",
        dest="nodes",
        help="A joint to test; repeat for several (default: 101 to 107)",
    )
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
    """Run the command with the operator lock, then free the bus.

    A command that moves joints opens the run's driver; any other opens
    the passive joint bus. Never both: each takes the operator lock.

    Returns:
        The command's exit code, or 1 with the reason said.
    """
    try:
        if args.command in motion.COMMANDS:
            return _run_motion(args, console)
        return _run_passive(args, console)
    except (RuntimeError, ImportError) as exc:
        console.say(str(exc))
        return 1
    except KeyboardInterrupt:
        console.say("Interrupted.")
        return 1


def _run_passive(args: argparse.Namespace, console: Console) -> int:
    """Open the passive joint bus, run the command, close the bus."""
    joints = tuple(getattr(args, "nodes", None) or JOINT_NODES)
    bus = JointBus(
        channel=args.channel,
        bitrate=CanBitrate(args.bitrate),
        reply_timeout_s=_REPLY_TIMEOUT_S,
    )
    with bus:
        session = Session(
            bus=bus,
            console=console,
            joints=joints,
            signs=dict(zip(JOINT_NODES, JOINT_MOUNTING_SIGNS, strict=True)),
        )
        return COMMANDS[args.command](args, session)


def _run_motion(args: argparse.Namespace, console: Console) -> int:
    """Run a command that moves joints; it opens and closes the driver."""
    config = ActuatorConfigKstx06Plus(
        name="kstx06plus-operator",
        actuator_model="KSTX06plus",
        channel=args.channel,
        bitrate=CanBitrate(args.bitrate),
        # No joint_signs: the config gives each joint its mounting's, so
        # the tool works in the foil's frame, as a run does.
        joint_nodes=JOINT_NODES,
        # The tool may take a joint as far as the ceiling, past a run's
        # default travel, to check it out before a run goes there.
        max_angle_deg=JOINT_ANGLE_LIMIT_DEG,
        startup_timeout_s=_STARTUP_TIMEOUT_S,
        wait_timeout_s=_NEUTRAL_TIMEOUT_S,
    )

    def open_joints() -> ActuatorKstx06Plus:
        return ActuatorKstx06Plus(config, lock_role="operator")

    session = motion.MotionSession(
        console=console,
        open_joints=open_joints,
        joints=tuple(getattr(args, "nodes", None) or JOINT_NODES),
    )
    return motion.COMMANDS[args.command](args, session)

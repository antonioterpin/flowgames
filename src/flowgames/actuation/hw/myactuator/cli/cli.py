"""CLI argument parsing and entry point for MyActuator motor control."""

from __future__ import annotations

import argparse
import signal
from types import FrameType

import goggles as gg

from flowgames.can import CanBitrate, CanBusBusyError
from flowgames.logging import attach_console
from flowgames.pids import track_current_process

from .commands import (
    cmd_channels,
    cmd_read_id,
    cmd_scan,
    cmd_set_id,
    cmd_speed,
    cmd_stop,
)
from .helpers import logger, parse_bitrate, parse_motor_speed


def _terminate(signum: int, frame: FrameType | None) -> None:
    """Unwind command cleanup on SIGTERM before exiting with signal status."""
    raise SystemExit(128 + signum)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    p = argparse.ArgumentParser(
        description="MYACTUATOR L-series CAN CLI via Kvaser canlib"
    )

    p.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Kvaser channel index (default: 0)",
    )
    p.add_argument(
        "--bitrate",
        type=parse_bitrate,
        default=CanBitrate.RATE_1M,
        help="CAN bitrate: 1M, 500K, 250K, 125K, ... (default: 1M)",
    )

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "channels", help="List physical Kvaser channels without sending frames"
    ).set_defaults(func=cmd_channels)
    p_scan = sub.add_parser(
        "scan",
        help="Find motor IDs by sending zero-speed commands; use an idle bus",
    )
    p_scan.add_argument(
        "--motor-id",
        type=int,
        action="append",
        help="Candidate motor ID (repeatable; default: 1..32)",
    )
    p_scan.set_defaults(func=cmd_scan)

    p_read = sub.add_parser(
        "read-id", help="Read CAN ID of the only motor on the bus"
    )
    p_read.add_argument(
        "--timeout",
        type=float,
        default=0.5,
        help="Reply timeout in seconds",
    )
    p_read.set_defaults(func=cmd_read_id)

    p_set = sub.add_parser(
        "set-id", help="Set CAN ID of the only motor on the bus"
    )
    p_set.add_argument("new_id", type=int, help="New CAN ID (1..32)")
    p_set.add_argument(
        "--timeout",
        type=float,
        default=0.5,
        help="Ack timeout in seconds",
    )
    p_set.add_argument(
        "--verify",
        action="store_true",
        help="Read back the CAN ID after setting it",
    )
    p_set.set_defaults(func=cmd_set_id)

    p_speed = sub.add_parser("speed", help="Set speed of one or more motors")
    p_speed.add_argument(
        "--motor",
        type=parse_motor_speed,
        action="append",
        required=True,
        help="Motor speed as ID=SPEED_RPM, e.g. --motor 1=60 --motor 2=-60",
    )
    p_speed.add_argument(
        "--seconds",
        type=float,
        default=10.0,
        help=(
            "How long to keep running before finishing (default: 10.0). Use 0"
            " for send-once."
        ),
    )
    p_speed.add_argument(
        "--send-rate-hz",
        type=float,
        default=20.0,
        help=(
            "If > 0, re-send speed commands cyclically at this rate (default:"
            " 20.0). Use 0 for send-once."
        ),
    )
    p_speed.add_argument(
        "--startup-burst",
        type=int,
        default=3,
        help="Repeat the initial command batch this many times (default: 3)",
    )
    p_speed.add_argument(
        "--inter-frame-delay-ms",
        type=float,
        default=2.0,
        help=(
            "Delay between writes to different motors in a batch (default:"
            " 2.0 ms)"
        ),
    )
    p_speed.add_argument(
        "--monitor",
        action="store_true",
        help="Log motor replies while running",
    )
    p_speed.add_argument(
        "--no-stop",
        action="store_true",
        help="Skip stopping after normal completion; still stop on errors",
    )
    p_speed.add_argument(
        "--read-timeout-ms",
        type=int,
        default=50,
        help=(
            "CAN read timeout in ms while monitoring / waiting for acks"
            " (default: 50)"
        ),
    )
    p_speed.add_argument(
        "--stop-ack-timeout",
        type=float,
        default=1.0,
        help="How long to wait for stop acks (default: 1.0 s)",
    )
    p_speed.set_defaults(func=cmd_speed)

    p_stop = sub.add_parser("stop", help="Stop one or more motors")
    p_stop.add_argument(
        "--motor-id",
        type=int,
        action="append",
        required=True,
        help="Motor ID to stop, repeat as needed",
    )
    p_stop.add_argument(
        "--inter-frame-delay-ms",
        type=float,
        default=2.0,
        help="Delay between stop writes to different motors (default: 2.0 ms)",
    )
    p_stop.add_argument(
        "--read-timeout-ms",
        type=int,
        default=50,
        help="CAN read timeout in ms while waiting for acks (default: 50)",
    )
    p_stop.add_argument(
        "--stop-ack-timeout",
        type=float,
        default=1.0,
        help="How long to wait for stop acks (default: 1.0 s)",
    )
    p_stop.set_defaults(func=cmd_stop)

    return p


def main() -> int:
    """CLI entry point.

    Returns:
        The command's exit code, or 1 if a FlowGames run (or another
        operator tool) is using the channel, which is logged as one error.
    """
    parser = build_parser()
    args = parser.parse_args()
    if args.channel < 0:
        parser.error("--channel must be non-negative")
    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`); the
    # atexit hook removes the record on every clean exit.
    track_current_process("myactuator_cli")
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        return args.func(args)
    except CanBusBusyError as error:
        logger.error(str(error))
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted; motor cleanup was attempted.")
        return 130
    except Exception as error:
        logger.error(f"MyActuator command failed: {error}")
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
        gg.finish()


__all__ = ["build_parser", "main"]

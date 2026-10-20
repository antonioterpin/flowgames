"""Command implementations for MyActuator CLI.

All reporting goes through the package's ``flowgames.myactuator_cli``
goggles logger; the CLI entry attaches a console handler.
"""

from __future__ import annotations

import math
from time import sleep
from typing import Any

from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator
from flowgames.actuation.hw.myactuator.protocol import (
    CANID_CONFIG_ARB_ID,
    DEG_S_PER_RPM,
    MyActuatorFeedback,
    MyActuatorReadIdCommand,
    MyActuatorSetIdCommand,
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    decode_can_id_reply,
    rx_id,
    tx_id,
)

from .bus import ERROR_FRAME_FLAG, MyActuatorBus, monotonic_time
from .helpers import (
    format_can_status,
    log_motor_status,
    logger,
)


def cmd_channels(args: Any) -> int:
    """List physical channel indices without opening the CAN bus."""
    channels = ActuatorMyActuator.detect_channel()
    if not channels:
        logger.error("No physical Kvaser CAN channels detected.")
        return 1
    logger.info("Physical Kvaser channel indices: " + ", ".join(channels))
    return 0


def cmd_scan(args: Any) -> int:
    """Inventory an idle bus using zero-speed probes, without changing IDs."""
    ids = args.motor_id
    if ids is not None and any(not 1 <= mid <= 32 for mid in ids):
        logger.error("Motor IDs must be in range 1..32.")
        return 2
    logger.warning("Scanning sends zero-speed commands; the bus must be idle.")
    found = ActuatorMyActuator.scan_bus(
        channel=args.channel, bitrate=args.bitrate, ids=ids
    )
    if not found:
        logger.error("No MyActuator motor replied; see scan diagnostics above.")
        return 1
    logger.info("Responding motor IDs: " + ", ".join(map(str, found)))
    return 0


def _valid_stop_settings(args: Any) -> bool:
    """Reject invalid stop timing before any CAN channel is opened."""
    for name, value, positive in (
        ("inter-frame-delay-ms", args.inter_frame_delay_ms, False),
        ("read-timeout-ms", args.read_timeout_ms, True),
        ("stop-ack-timeout", args.stop_ack_timeout, True),
    ):
        if not math.isfinite(value) or value < 0 or (positive and value == 0):
            qualifier = "positive" if positive else "non-negative"
            logger.error(f"--{name} must be finite and {qualifier}.")
            return False
    return True


def send_speed_batch(
    bus: MyActuatorBus,
    motor_speeds_rpm: dict[int, float],
    announce: bool = False,
    inter_frame_delay_s: float = 0.002,
    repeats: int = 1,
) -> None:
    """Send all motor setpoints (in RPM), optionally repeating the whole batch.

    The order is preserved from the CLI arguments.
    A small gap between writes helps with some firmware / bus combinations.
    """
    items = list(motor_speeds_rpm.items())

    for rep in range(repeats):
        for motor_id, target_rpm in items:
            speed_dps = target_rpm * DEG_S_PER_RPM
            bus.write_motor(
                motor_id,
                bytes(
                    MyActuatorSpeedCommand(
                        motor_id=motor_id, speed_dps=speed_dps
                    ).to_bytes()
                ),
            )
            bus.flush_tx()

            if announce and rep == 0:
                logger.info(
                    f"sent A2 to motor {motor_id} "
                    f"on 0x{tx_id(motor_id):X} "
                    f"target={target_rpm:.1f} RPM"
                )

            if inter_frame_delay_s > 0:
                sleep(inter_frame_delay_s)


def cmd_read_id(args) -> int:
    """Read and display the CAN ID of the only motor on the bus."""
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        logger.error("--timeout must be finite and positive.")
        return 2
    logger.warning("read-id requires exactly one powered motor on the bus.")
    with MyActuatorBus(args.channel, args.bitrate) as bus:
        logger.info(f"Bus status: {format_can_status(bus.read_status())}")
        bus.drain()

        payload = MyActuatorReadIdCommand().to_bytes()
        bus.write(CANID_CONFIG_ARB_ID, bytes(payload))
        bus.flush_tx()
        logger.info(
            f"sent read-id on 0x{CANID_CONFIG_ARB_ID:X}:"
            f" {bytes(payload).hex(' ')}"
        )

        def is_reply(f):
            return (
                f.id == CANID_CONFIG_ARB_ID
                and f.dlc == 8
                and len(f.data) >= 8
                and f.data[0] == 0x79
                and f.data[2] == 0x01
            )

        reply = bus.wait_for(is_reply, timeout_s=args.timeout)
        if reply is None:
            logger.error("No CAN-ID reply received.")
            return 1

        raw, decoded = decode_can_id_reply(bytes(reply.data))
        logger.info(f"reply data: {bytes(reply.data[:8]).hex(' ')}")
        logger.info(f"raw value: 0x{raw:04X}")
        logger.info(f"decoded CAN ID: {decoded}")
        logger.info(f"motor command ID: 0x{tx_id(decoded):03X}")
        logger.info(f"motor reply   ID: 0x{rx_id(decoded):03X}")
        logger.info(f"Bus status: {format_can_status(bus.read_status())}")
        return 0


def cmd_set_id(args) -> int:
    """Set the CAN ID of the only motor on the bus and optionally verify."""
    if not (1 <= args.new_id <= 32):
        logger.error("new CAN ID must be in 1..32")
        return 2

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        logger.error("--timeout must be finite and positive.")
        return 2

    with MyActuatorBus(args.channel, args.bitrate) as bus:
        logger.info(f"Bus status: {format_can_status(bus.read_status())}")
        logger.warning(
            "only one motor should be powered on the bus for set-id."
        )
        bus.drain()

        payload = MyActuatorSetIdCommand(new_id=args.new_id).to_bytes()
        bus.write(CANID_CONFIG_ARB_ID, bytes(payload))
        bus.flush_tx()
        logger.info(
            f"sent set-id on 0x{CANID_CONFIG_ARB_ID:X}:"
            f" {bytes(payload).hex(' ')}"
        )

        def is_ack(f):
            return (
                f.id == CANID_CONFIG_ARB_ID
                and f.dlc == 8
                and bytes(f.data[:8]) == bytes(payload)
            )

        ack = bus.wait_for(is_ack, timeout_s=args.timeout)
        if ack is None:
            logger.error("No set-id acknowledgement received.")
            return 1

        logger.info(f"set-id acknowledged: {bytes(ack.data[:8]).hex(' ')}")

        if args.verify:
            sleep(0.1)
            bus.drain(duration_ms=50)
            read_payload = MyActuatorReadIdCommand().to_bytes()
            bus.write(CANID_CONFIG_ARB_ID, bytes(read_payload))
            bus.flush_tx()

            def is_read_reply(f):
                return (
                    f.id == CANID_CONFIG_ARB_ID
                    and f.dlc == 8
                    and len(f.data) >= 8
                    and f.data[0] == 0x79
                    and f.data[2] == 0x01
                )

            reply = bus.wait_for(is_read_reply, timeout_s=args.timeout)
            if reply is None:
                logger.error(
                    "Set acknowledged, but no readback reply received."
                )
                return 1

            raw, decoded = decode_can_id_reply(bytes(reply.data))
            logger.info(f"verify reply: {bytes(reply.data[:8]).hex(' ')}")
            logger.info(f"raw value: 0x{raw:04X}")
            logger.info(f"decoded CAN ID: {decoded}")
            if decoded != args.new_id:
                logger.warning(f"requested {args.new_id}, read back {decoded}")
                return 1

        logger.info(f"Bus status: {format_can_status(bus.read_status())}")
        return 0


def _valid_motor_speeds(motors: list[tuple[int, float]]) -> bool:
    """Validate motor identities and wire-representable speeds before I/O."""
    motor_speeds = dict(motors)
    if not motor_speeds:
        logger.error("At least one --motor ID=SPEED is required.")
        return False
    if len(motor_speeds) != len(motors):
        logger.error("Duplicate motor IDs are not allowed.")
        return False
    if any(not 1 <= mid <= 32 for mid in motor_speeds):
        logger.error("Motor IDs must be in range 1..32.")
        return False
    if any(
        not math.isfinite(speed) or abs(speed * DEG_S_PER_RPM * 100) > 2**31 - 1
        for speed in motor_speeds.values()
    ):
        logger.error("Motor speed must be finite and fit the CAN speed field.")
        return False
    return True


def _speed_settings(
    args: Any,
) -> tuple[dict[int, float], float | None, float] | None:
    """Validate speed-command arguments and return normalized settings.

    Args:
        args: Parsed CLI namespace containing motor, rate, delay, and burst
            options.

    Returns:
        Motor speeds, optional resend period, and inter-frame delay in seconds,
        or ``None`` when validation fails.
    """
    if not _valid_motor_speeds(args.motor):
        return None
    motor_speeds = dict(args.motor)
    for name, value in (
        ("send-rate-hz", args.send_rate_hz),
        ("seconds", args.seconds),
    ):
        if not math.isfinite(value) or value < 0:
            logger.error(f"--{name} must be finite and non-negative.")
            return None
    if not _valid_stop_settings(args):
        return None
    if args.startup_burst < 1:
        logger.error("--startup-burst must be >= 1")
        return None

    resend_period = (
        None if args.send_rate_hz == 0 else (1.0 / args.send_rate_hz)
    )
    inter_frame_delay_s = args.inter_frame_delay_ms / 1000.0
    return motor_speeds, resend_period, inter_frame_delay_s


def _log_monitored_frame(frame: Any, motor_speeds: dict[int, float]) -> None:
    """Decode and log one monitored status frame when it matches a motor.

    Args:
        frame: CAN frame read from the monitored bus.
        motor_speeds: Configured motors used to identify relevant replies.
    """
    if frame.flags & ERROR_FRAME_FLAG:
        logger.warning(
            f"error-frame data={list(frame.data)}"
            f" flags=0x{int(frame.flags):X}"
        )
        return
    for motor_id in motor_speeds:
        if (
            frame.id == rx_id(motor_id)
            and frame.dlc == 8
            and len(frame.data) == 8
            and frame.data[0] in MyActuatorFeedback.REPLY_COMMAND_BYTES
        ):
            feedback = MyActuatorFeedback.from_bytes(
                motor_id=motor_id, data=bytes(frame.data)
            )
            log_motor_status(feedback)
            return


def _run_speed_loop(
    bus: MyActuatorBus,
    args: Any,
    motor_speeds: dict[int, float],
    resend_period: float | None,
    inter_frame_delay_s: float,
) -> None:
    """Resend speed commands and optionally monitor feedback until expiry.

    Args:
        bus: Open MyActuator CAN bus.
        args: Parsed CLI namespace containing duration and monitoring options.
        motor_speeds: Target speed in RPM for each configured motor.
        resend_period: Interval between command batches, or ``None`` to send
            only the startup batch.
        inter_frame_delay_s: Delay between motor frames within a batch.
    """
    start_time = monotonic_time()
    end_time = start_time + max(0.0, args.seconds)
    next_send_time = (
        None if resend_period is None else start_time + resend_period
    )

    while monotonic_time() < end_time:
        now = monotonic_time()
        if (
            resend_period is not None
            and next_send_time is not None
            and now >= next_send_time
        ):
            send_speed_batch(
                bus,
                motor_speeds,
                announce=False,
                inter_frame_delay_s=inter_frame_delay_s,
                repeats=1,
            )
            while next_send_time <= now:
                next_send_time += resend_period

        if not args.monitor:
            sleep(0.001)
            continue
        next_deadline = (
            end_time
            if next_send_time is None
            else min(end_time, next_send_time)
        )
        timeout_s = max(0.0, next_deadline - monotonic_time())
        timeout_ms = min(args.read_timeout_ms, max(0, int(timeout_s * 1000)))
        frame = bus.read_frame(timeout_ms=timeout_ms)
        if frame is not None:
            _log_monitored_frame(frame, motor_speeds)


def _send_stop_commands(
    bus: MyActuatorBus,
    motor_speeds: dict[int, float],
    inter_frame_delay_s: float,
) -> set[int]:
    """Attempt every motor's stop even if an earlier write or flush fails.

    Args:
        bus: Open MyActuator CAN bus.
        motor_speeds: Configured motors whose IDs receive stop commands.
        inter_frame_delay_s: Delay between successive stop frames.

    Returns:
        IDs whose stop command could not be sent successfully.
    """
    failed: set[int] = set()
    logger.info("Stopping motors...")
    for motor_id in motor_speeds:
        try:
            bus.write_motor(
                motor_id,
                bytes(MyActuatorStopCommand(motor_id=motor_id).to_bytes()),
            )
            bus.flush_tx()
            logger.info(
                f"sent 0x81 stop to motor {motor_id} on 0x{tx_id(motor_id):X}"
            )
        except Exception as error:
            failed.add(motor_id)
            logger.error(f"Stop write failed for motor {motor_id}: {error}")
        if inter_frame_delay_s > 0:
            sleep(inter_frame_delay_s)
    return failed


def _wait_for_stop_acknowledgements(
    bus: MyActuatorBus,
    args: Any,
    motor_speeds: dict[int, float],
) -> set[int]:
    """Collect stop acknowledgements until all arrive or the budget expires.

    Args:
        bus: Open MyActuator CAN bus.
        args: Parsed CLI namespace containing acknowledgement timeout options.
        motor_speeds: Configured motors expected to acknowledge the stop.

    Returns:
        Motor IDs whose valid stop acknowledgements arrived in time.
    """
    deadline = monotonic_time() + args.stop_ack_timeout
    acknowledged: set[int] = set()
    while monotonic_time() < deadline and len(acknowledged) < len(motor_speeds):
        remaining_ms = max(0, int((deadline - monotonic_time()) * 1000))
        frame = bus.read_frame(
            timeout_ms=min(args.read_timeout_ms, remaining_ms)
        )
        if frame is None or frame.flags & ERROR_FRAME_FLAG:
            continue
        for motor_id in motor_speeds:
            if (
                motor_id not in acknowledged
                and frame.id == rx_id(motor_id)
                and frame.dlc == 8
                and len(frame.data) == 8
                and frame.data[0] == MyActuatorStopCommand.COMMAND_BYTE
            ):
                acknowledged.add(motor_id)
                logger.info(f"motor {motor_id} stop acknowledged")
                break
    return acknowledged


def _stop_motors(
    bus: MyActuatorBus, args: Any, motor_speeds: dict[int, float]
) -> bool:
    """Attempt all stops and report whether every motor acknowledged.

    Args:
        bus: Open bus used to send stops and receive acknowledgements.
        args: Validated CLI timing options.
        motor_speeds: Motor IDs to stop; values are ignored.

    Returns:
        True only when all writes succeed and all motors acknowledge.
    """
    failed = _send_stop_commands(
        bus, motor_speeds, args.inter_frame_delay_ms / 1000.0
    )
    try:
        acknowledged = _wait_for_stop_acknowledgements(bus, args, motor_speeds)
    except Exception as error:
        logger.error(f"Could not read stop acknowledgements: {error}")
        acknowledged = set()
    missing = sorted(set(motor_speeds) - acknowledged)
    if missing:
        logger.error(
            f"Stop acknowledgement missing from motors: {missing}; "
            "their stopped state is unconfirmed."
        )
    return not failed and not missing


def cmd_speed(args) -> int:
    """Run a bounded speed command, stopping on errors and interruption.

    Args:
        args: Parsed CLI namespace for the speed command.

    Returns:
        Zero on success, one for unconfirmed stops, two for invalid arguments.
    """
    settings = _speed_settings(args)
    if settings is None:
        return 2
    motor_speeds, resend_period, inter_frame_delay_s = settings

    with MyActuatorBus(args.channel, args.bitrate) as bus:
        logger.info(f"Bus status: {format_can_status(bus.read_status())}")
        bus.drain()
        completed = False
        stopped = True
        try:
            logger.info("Sending speed commands...")
            send_speed_batch(
                bus,
                motor_speeds,
                announce=True,
                inter_frame_delay_s=inter_frame_delay_s,
                repeats=args.startup_burst,
            )
            _run_speed_loop(
                bus, args, motor_speeds, resend_period, inter_frame_delay_s
            )
            completed = True
        finally:
            if not args.no_stop or not completed:
                stopped = _stop_motors(bus, args, motor_speeds)
        if args.no_stop:
            logger.warning("Leaving motors running (--no-stop set).")
        return 0 if stopped else 1


def cmd_stop(args) -> int:
    """Stop all requested motors; fail if any stop is unconfirmed."""
    motor_ids = list(dict.fromkeys(args.motor_id))
    if not motor_ids or any(not 1 <= mid <= 32 for mid in motor_ids):
        logger.error("Provide at least one --motor-id in range 1..32.")
        return 2
    if not _valid_stop_settings(args):
        return 2
    with MyActuatorBus(args.channel, args.bitrate) as bus:
        bus.drain()
        return (
            0 if _stop_motors(bus, args, dict.fromkeys(motor_ids, 0.0)) else 1
        )


__all__ = [
    "cmd_channels",
    "cmd_read_id",
    "cmd_scan",
    "cmd_set_id",
    "cmd_speed",
    "cmd_stop",
    "send_speed_batch",
]

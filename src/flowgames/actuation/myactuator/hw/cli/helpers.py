"""Utility functions for MyActuator CLI."""

from __future__ import annotations

import argparse
import math

import goggles as gg

from flowgames.actuation.myactuator.hw.protocol import (
    DEG_S_PER_RPM,
    MyActuatorFeedback,
)
from flowgames.can import CanBitrate

# The CLI's single logger, shared by every module of the package; the CLI
# entry attaches the console handler so it reaches the terminal too.
logger = gg.get_logger(
    "flowgames.myactuator_cli", scope="flowgames.myactuator_cli"
)


def parse_bitrate(value: str) -> CanBitrate:
    """Parse a bitrate without requiring the native CAN driver."""
    try:
        bitrate = CanBitrate(value.strip().upper())
    except ValueError:
        valid = ", ".join(b.value for b in CanBitrate)
        raise argparse.ArgumentTypeError(
            f"Unsupported bitrate '{value}'. Valid: {valid}"
        )
    return bitrate


def parse_motor_speed(item: str) -> tuple[int, float]:
    """Parse '31=200' into (31, 200.0) where speed is in RPM."""
    if "=" not in item:
        raise argparse.ArgumentTypeError(
            "Expected MOTOR_ID=SPEED_RPM, e.g. 31=200"
        )
    motor_s, speed_s = item.split("=", 1)
    try:
        motor_id = int(motor_s)
        speed = float(speed_s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Invalid motor/speed spec '{item}': {e}"
        ) from e
    if not (1 <= motor_id <= 32):
        raise argparse.ArgumentTypeError(
            f"motor id must be in range 1..32, got {motor_id}"
        )
    if not math.isfinite(speed):
        raise argparse.ArgumentTypeError("Motor speed must be finite.")
    return motor_id, speed


def format_can_status(status) -> str:
    """Format a Kvaser canlib status into a human-readable string.

    ERROR_ACTIVE is the normal CAN operating state (low error counter).
    Only ERROR_PASSIVE and BUS_OFF indicate degraded bus health.
    """
    flags = []
    flag_map = {
        "ERROR_ACTIVE": "(ok)",
        "ERROR_PASSIVE": "WARNING",
        "BUS_OFF": "CRITICAL",
        "ERROR_WARNING": "WARNING",
        "RX_PENDING": "(rx pending)",
        "TX_PENDING": "(tx pending)",
    }
    raw = str(status)
    for name, label in flag_map.items():
        if name in raw:
            flags.append(f"{name} {label}")
    return " | ".join(flags) if flags else raw


def log_motor_status(feedback: MyActuatorFeedback) -> None:
    """Log a one-line summary of motor feedback in human-readable units."""
    speed_rpm = feedback.speed_dps / DEG_S_PER_RPM
    logger.info(
        f"motor={feedback.motor_id} "
        f"temp={feedback.temp_c}C "
        f"iq={feedback.iq_a:.2f}A "
        f"speed={speed_rpm:.1f} RPM "
        f"angle={feedback.angle_deg} deg"
    )


__all__ = [
    "format_can_status",
    "log_motor_status",
    "logger",
    "parse_bitrate",
    "parse_motor_speed",
]

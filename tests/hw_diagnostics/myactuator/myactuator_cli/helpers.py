"""Utility functions for MyActuator CLI."""

from __future__ import annotations

import argparse

from flowgames.actuation.hw.myactuator.protocol import (
    CanBitrate,
    MyActuatorFeedback,
    to_canlib_bitrate,
)

# Wire unit is deg/s; CLI uses RPM.  1 RPM = 360 deg / 60 s = 6 deg/s.
_DEG_S_PER_RPM = 6.0


def parse_bitrate(value: str) -> int:
    """Parse a CAN bitrate string to its canlib integer constant."""
    try:
        bitrate = CanBitrate(value.strip().upper())
    except ValueError:
        valid = ", ".join(b.value for b in CanBitrate)
        raise argparse.ArgumentTypeError(
            f"Unsupported bitrate '{value}'. Valid: {valid}"
        )
    return to_canlib_bitrate(bitrate)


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


def print_motor_status(feedback: MyActuatorFeedback) -> None:
    """Print a one-line summary of motor feedback in human-readable units.

    A deliberate print: ``--monitor`` streams this at the CAN reply rate, a
    high-rate console ticker that would flood the structured goggles sinks
    (see docs/standards/code-organization.md, "Logging vs. print").
    """
    speed_rpm = feedback.speed_dps / _DEG_S_PER_RPM
    print(
        f"motor={feedback.motor_id} "
        f"temp={feedback.temp_c}C "
        f"iq={feedback.iq_a:.2f}A "
        f"speed={speed_rpm:.1f} RPM "
        f"angle={feedback.angle_deg} deg"
    )


__all__ = [
    "parse_bitrate",
    "parse_motor_speed",
    "format_can_status",
    "print_motor_status",
    "_DEG_S_PER_RPM",
]

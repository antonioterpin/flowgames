"""Hardware diagnostic script for MyActuator CAN bus motors.

Runs one or more motors at configurable constant or sinusoidal speeds (in RPM)
and prints speed feedback per motor. Useful for quickly verifying that CAN
motors spin and respond correctly.

"""

import argparse
import datetime
import os
import time
from dataclasses import dataclass
from typing import cast

import goggles as gg
import numpy as np

from flowgames.actuation import get_actuator, get_actuator_config_from_dict
from flowgames.actuation.hw import ActuatorMyActuator
from flowgames.settings import WANDB_PROJECT

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_myactuator",
    scope="flowgames.hw_diagnostics.actuation_myactuator",
    with_metrics=True,
)

gg.attach(
    gg.ConsoleHandler(
        name="flowgames.console",
        level=gg.INFO,
    ),
    scopes=["flowgames"],
)


@dataclass
class MotorSpec:
    """Per-motor actuation specification."""

    motor_id: int
    bias_rpm: float
    ampl_rpm: float = 0.0
    freq_hz: float = 0.0


def parse_motor_spec(item: str) -> MotorSpec:
    """Parse 'ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]]' into a MotorSpec.

    Examples:
        '1=60'          motor 1, constant 60 RPM
        '2=-60'         motor 2, constant -60 RPM
        '3=0:100:1.0'   motor 3, 0 RPM bias + 100*sin(2*pi*1*t) RPM
        '4=50:30:2.0'   motor 4, 50 RPM bias + 30*sin(2*pi*2*t) RPM
    """
    if "=" not in item:
        raise argparse.ArgumentTypeError(
            "Expected MOTOR_ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]], "
            "e.g. 1=60 or 2=0:100:1.0"
        )
    motor_s, rest = item.split("=", 1)
    parts = rest.split(":")
    try:
        motor_id = int(motor_s)
        bias_rpm = float(parts[0])
        ampl_rpm = float(parts[1]) if len(parts) > 1 else 0.0
        freq_hz = float(parts[2]) if len(parts) > 2 else 0.0
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Invalid motor spec '{item}': {e}"
        ) from e
    return MotorSpec(
        motor_id=motor_id, bias_rpm=bias_rpm, ampl_rpm=ampl_rpm, freq_hz=freq_hz
    )


def _format_feedback(
    fb_rpm: float,
    mid: int,
    now: float,
    last_valid: dict[int, tuple[float, float]],
) -> tuple[str, float, float]:
    """Format one motor's feedback, falling back to last-known + age.

    Args:
        fb_rpm: Current feedback in RPM (may be NaN when stale).
        mid: Motor CAN id.
        now: Current loop timestamp (seconds).
        last_valid: Per-motor (rpm, timestamp) of the last valid reply;
            updated in place.

    Returns:
        ``(display, logged_rpm, age_s)`` where ``display`` is the console
        string and ``age_s`` is 0 for a fresh reply, the staleness for a
        last-known value, or NaN if the motor has never replied.
    """
    if not np.isnan(fb_rpm):
        last_valid[mid] = (float(fb_rpm), now)
        return f"{float(fb_rpm):+6.1f} RPM", float(fb_rpm), 0.0
    if mid in last_valid:
        logged_rpm, ts = last_valid[mid]
        age_s = now - ts
        return f"{logged_rpm:+6.1f} RPM ({age_s:.2f}s old)", logged_rpm, age_s
    return "  --    RPM (no reply yet)", float("nan"), float("nan")


def _decelerate_to_stop(
    actuator: ActuatorMyActuator,
    specs: list["MotorSpec"],
    period: float,
    hold_s: float = 0.5,
) -> None:
    """Hold a sustained zero-speed command so the motors actually halt.

    A single zero frame (as in ``stop()``) may not reliably stop a
    speed-loop motor, so we keep commanding zero for a short window.

    Args:
        actuator: The actuator to command.
        specs: Motor specs under test.
        period: Command period in seconds.
        hold_s: How long to keep commanding zero.
    """
    logger.info("Decelerating motors to a stop...")
    zero = {spec.motor_id: 0.0 for spec in specs}
    hold_until = time.perf_counter() + hold_s
    while time.perf_counter() < hold_until:
        actuator.apply(zero)
        time.sleep(period)


def run_actuation(
    specs: list[MotorSpec],
    actuator: ActuatorMyActuator,
    seconds: float,
    rate_hz: float,
) -> None:
    """Run multi-motor actuation according to per-motor specs.

    Args:
        specs: Per-motor actuation specs (bias, amplitude, frequency in RPM/Hz).
        actuator: Initialized ActuatorMyActuator instance.
        seconds: Total run duration in seconds. Use <= 0 for indefinite.
        rate_hz: Command loop rate in Hz.
    """
    # post-init guarantees concrete tuples on both config fields
    cfg = actuator.config
    max_speed_per_motor: dict[int, float] = dict(
        zip(
            cfg.motor_ids,  # pyright: ignore[reportArgumentType]
            cfg.max_actuation_speed,  # pyright: ignore[reportArgumentType]
        )
    )

    for spec in specs:
        ms = max_speed_per_motor[spec.motor_id]
        peak = abs(spec.bias_rpm) + abs(spec.ampl_rpm)
        if peak > ms:
            raise ValueError(
                f"Motor {spec.motor_id}: peak speed {peak:.1f} RPM exceeds "
                f"max_actuation_speed {ms:.1f} RPM. "
                "Reduce bias_rpm or ampl_rpm."
            )

    period = 1.0 / rate_hz
    run_indefinitely = seconds <= 0

    with gg.GracefulShutdown() as g:
        actuator.apply({spec.motor_id: 0.0 for spec in specs})

        summary = "  |  ".join(
            f"motor {s.motor_id}: {s.bias_rpm:+.1f} RPM"
            + (
                f" + {s.ampl_rpm:.1f}*sin(2*pi*{s.freq_hz:.2f}Hz*t)"
                if s.ampl_rpm != 0.0
                else ""
            )
            for s in specs
        )
        logger.info(f"Starting | {summary}")

        # perf_counter(): the highest-resolution monotonic clock, meant for
        # measuring short intervals. time()/monotonic() are ~15 ms coarse on
        # Windows, so two 30 Hz iterations could read the same value -- a zero
        # dt that crashed the real_freq division below. (now also feeds the
        # feedback-age math; last_valid stores the same clock, so it stays
        # self-consistent.)
        t0 = time.perf_counter()
        end_time = t0 + seconds
        next_command = t0
        last_loop_time: float | None = None
        # Per-motor last *valid* feedback so we can show last-known + age
        # instead of a bare NaN when a reply is momentarily stale.
        last_valid: dict[int, tuple[float, float]] = {}

        while not g.stop:
            now = time.perf_counter()
            if not run_indefinitely and now >= end_time:
                break
            if now < next_command:
                time.sleep(1e-5)
                continue
            next_command += period

            t = now - t0
            real_freq = (
                0.0 if last_loop_time is None else 1.0 / (now - last_loop_time)
            )
            last_loop_time = now

            command: dict[int, float] = {}
            for spec in specs:
                if spec.ampl_rpm != 0.0 and spec.freq_hz > 0.0:
                    rpm = spec.bias_rpm + spec.ampl_rpm * np.sin(
                        2 * np.pi * spec.freq_hz * t
                    )
                else:
                    rpm = spec.bias_rpm
                command[spec.motor_id] = (
                    rpm / max_speed_per_motor[spec.motor_id]
                )

            actuator.apply(command)
            feedback = actuator.get_feedback()

            step = int(t * rate_hz)
            motor_parts = []
            for i, spec in enumerate(specs):
                mid = spec.motor_id
                target_rpm = command[mid] * max_speed_per_motor[mid]
                fb_rpm = feedback[i] if i < len(feedback) else float("nan")

                fb_str, logged_rpm, age_s = _format_feedback(
                    fb_rpm, mid, now, last_valid
                )
                motor_parts.append(
                    f"motor {mid}: {target_rpm:+6.1f} -> {fb_str}"
                )
                logger.scalar(
                    name=f"motor_{mid}/target_rpm", value=target_rpm, step=step
                )
                logger.scalar(
                    name=f"motor_{mid}/feedback_rpm",
                    value=logged_rpm,
                    step=step,
                )
                logger.scalar(
                    name=f"motor_{mid}/feedback_age_s", value=age_s, step=step
                )
            logger.scalar(name="loop_freq_hz", value=real_freq, step=step)

            print(
                f"t={t:6.2f}s  {real_freq:5.1f} Hz  |  "
                + "  |  ".join(motor_parts)
            )

        _decelerate_to_stop(actuator, specs, period)


if __name__ == "__main__":
    # Resolve the config relative to this file so the script works from
    # any working directory (ops people don't always run from repo root).
    _config_path = os.path.normpath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "configs",
            "myactuator.yaml",
        )
    )
    config = gg.load_configuration(_config_path)

    parser = argparse.ArgumentParser(
        description="Hardware diagnostic for MyActuator CAN bus motors"
    )
    parser.add_argument(
        "--motor",
        type=parse_motor_spec,
        action="append",
        required=True,
        metavar="ID=BIAS[:AMPL[:FREQ]]",
        help=(
            "Motor spec: ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]]. "
            "Repeat for multiple motors. "
            "Examples:--motor 1=60 --motor 2=0:100:1.0"
        ),
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=10.0,
        help="Run duration in seconds (default: 10.0; use 0 for indefinite)",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=30.0,
        help="Command loop rate in Hz (default: 30.0)",
    )
    parser.add_argument(
        "--detect-channel",
        action="store_true",
        help="Auto-detect Kvaser CAN channel (overrides config)",
    )

    args = parser.parse_args()
    specs: list[MotorSpec] = args.motor

    if args.detect_channel:
        channels = ActuatorMyActuator.detect_port()
        if not channels:
            logger.error("No Kvaser CAN device detected.")
            gg.finish()
            raise SystemExit(1)
        config["channel"] = int(channels[0])
        logger.info(f"Detected Kvaser channel: {channels[0]}")

    # Override motor_ids so the actuator addresses exactly the motors under
    # test.
    config["motor_ids"] = [s.motor_id for s in specs]

    # Setup WandB logging
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    gg.attach(
        gg.WandBHandler(
            project=WANDB_PROJECT,
            config={
                "experiment": "actuation_myactuator",
                "motors": str(
                    {
                        s.motor_id: f"{s.bias_rpm}:{s.ampl_rpm}:{s.freq_hz}"
                        for s in specs
                    }
                ),
                "seconds": str(args.seconds),
                "rate_hz": str(args.rate_hz),
                "run": timestamp,
            },
        ),
        scopes=["flowgames"],
    )

    actuator = None
    try:
        actuator = get_actuator(get_actuator_config_from_dict(config))
        actuator = cast(ActuatorMyActuator, actuator)
        run_actuation(specs, actuator, args.seconds, args.rate_hz)
    except ValueError as e:
        logger.error(f"Invalid actuation parameters: {e}")
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        if actuator is not None:
            try:
                actuator.stop()
            except Exception:
                pass
            # Explicitly release the CAN channel; stop() only zeroes
            # speed and does not busOff/close the Kvaser handle, so
            # rapid re-runs would otherwise fail to reopen it.
            try:
                # concrete actuator defines close()
                actuator.close()  # pyright: ignore[reportAttributeAccessIssue]
            except Exception:
                pass
        gg.finish()

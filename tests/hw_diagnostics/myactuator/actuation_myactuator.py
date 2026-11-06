"""Hardware diagnostic script for MyActuator CAN bus motors.

Runs constant or sinusoidal speed (RPM), current (mA), or position
(revolutions) references and prints feedback per motor. Useful for quickly
verifying that CAN motors spin and respond correctly.

"""

import argparse
import math
import time
from typing import cast

import goggles as gg
import numpy as np

from flowgames.actuation import get_actuator, get_actuator_config_from_dict
from flowgames.actuation.myactuator.hw import ActuatorMyActuator
from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from tests.hw_diagnostics._harness import (
    MotorSpec,
    PacedLoop,
    attach_wandb,
    default_config_path,
    load_local_config,
    parse_motor_spec,
    resolve_device_or_exit,
    validate_motor_peaks,
)

DEFAULT_CONFIG = default_config_path(
    __file__, "..", "configs", "myactuator.yaml"
)

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_myactuator",
    scope="flowgames.hw_diagnostics",
    with_metrics=True,
)


def _format_feedback(
    fb_rpm: float,
    mid: int,
    now: float,
    last_valid: dict[int, tuple[float, float]],
    unit: str = "RPM",
) -> tuple[str, float, float]:
    """Format one motor's feedback, falling back to last-known + age.

    Args:
        fb_rpm: Current feedback in mode units (RPM, mA, or revolutions);
            may be NaN when stale.
        mid: Motor CAN id.
        now: Current loop timestamp (seconds).
        last_valid: Per-motor (value, timestamp) of the last valid reply;
            updated in place.
        unit: Physical unit label for the selected mode.

    Returns:
        ``(display, logged_rpm, age_s)`` where ``display`` is the console
        string, ``logged_rpm`` is the feedback in mode units, and ``age_s``
        is 0 for a fresh reply, the staleness for a
        last-known value, or NaN if the motor has never replied.
    """
    if not np.isnan(fb_rpm):
        last_valid[mid] = (float(fb_rpm), now)
        return f"{float(fb_rpm):+6.1f} {unit}", float(fb_rpm), 0.0
    if mid in last_valid:
        logged_rpm, ts = last_valid[mid]
        age_s = now - ts
        return (
            f"{logged_rpm:+6.1f} {unit} ({age_s:.2f}s old)",
            logged_rpm,
            age_s,
        )
    return f"  --    {unit} (no reply yet)", float("nan"), float("nan")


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


# Keep mode-specific scaling and the diagnostic loop in one lifecycle.
def run_actuation(  # noqa: PLR0912, PLR0915
    specs: list[MotorSpec],
    actuator: ActuatorMyActuator,
    seconds: float,
    rate_hz: float,
) -> None:
    """Run multi-motor actuation according to per-motor specs.

    Args:
        specs: Per-motor actuation specs (bias and amplitude in RPM, mA,
            or revolutions according to mode; frequency in Hz).
        actuator: Initialized ActuatorMyActuator instance.
        seconds: Total run duration in seconds. Use <= 0 for indefinite.
        rate_hz: Command loop rate in Hz.
    """
    # config.__post_init__ normalizes both fields to concrete per-motor
    # tuples; the declared (caller-permissive) config types do not capture
    # that, so narrow them here.
    cfg = actuator.config
    max_speed_per_motor: dict[int, float] = dict(
        zip(
            cast("tuple[int, ...]", cfg.motor_ids),
            cast("tuple[float, ...]", cfg.max_actuation_speed),
        )
    )

    mode = actuator.mode
    unit = {"speed": "rpm", "current": "mA", "position": "rev"}[mode]
    position_bounds = {}
    if mode == "current":
        currents = cfg.max_actuation_current
        assert isinstance(
            currents, tuple
        ), "Current limits must be normalized to a per-motor tuple"
        max_speed_per_motor = dict(zip(actuator.motor_ids, currents))
    elif mode == "position":
        lows, highs = cfg.position_min, cfg.position_max
        assert isinstance(
            lows, tuple
        ), "Expected position_min to be normalized to a per-motor tuple"
        assert isinstance(
            highs, tuple
        ), "Expected position_max to be normalized to a per-motor tuple"
        position_bounds = dict(zip(actuator.motor_ids, zip(lows, highs)))
    if mode == "speed":
        validate_motor_peaks(specs, max_speed_per_motor)
    else:
        for spec in specs:
            low, high = (
                position_bounds[spec.motor_id]
                if mode == "position"
                else (
                    -max_speed_per_motor[spec.motor_id],
                    max_speed_per_motor[spec.motor_id],
                )
            )
            if (
                spec.bias_rpm - abs(spec.ampl_rpm) < low
                or spec.bias_rpm + abs(spec.ampl_rpm) > high
            ):
                raise ValueError(
                    f"Motor {spec.motor_id}: reference exceeds {mode} "
                    f"bounds [{low}, {high}]."
                )

    period = 1.0 / rate_hz
    run_indefinitely = seconds <= 0

    with gg.GracefulShutdown() as g:
        if mode == "speed":
            actuator.apply({spec.motor_id: 0.0 for spec in specs})

        display_unit = "RPM" if mode == "speed" else unit
        summary = "  |  ".join(
            f"motor {s.motor_id}: {s.bias_rpm:+.1f} {display_unit}"
            + (
                f" + {s.ampl_rpm:.1f}*sin(2*pi*{s.freq_hz:.2f}Hz*t)"
                if s.ampl_rpm != 0.0
                else ""
            )
            for s in specs
        )
        logger.info(f"Starting | {summary}")

        pace = PacedLoop(rate_hz)
        t0 = pace.t0
        end_time = t0 + seconds
        last_loop_time: float | None = None
        # Per-motor last *valid* feedback so we can show last-known + age
        # instead of a bare NaN when a reply is momentarily stale.
        last_valid: dict[int, tuple[float, float]] = {}

        while not g.stop:
            if not run_indefinitely and time.perf_counter() >= end_time:
                break
            if not pace.ready():
                continue
            now = time.perf_counter()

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
                if mode == "position":
                    low, high = position_bounds[spec.motor_id]
                    command[spec.motor_id] = 2 * (rpm - low) / (high - low) - 1
                else:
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
                if mode == "position":
                    low, high = position_bounds[mid]
                    target_rpm = (
                        low + (command[mid] + 1) / 2 * (high - low)
                    ) % 1.0
                fb_rpm = feedback[i] if i < len(feedback) else float("nan")

                fb_str, logged_rpm, age_s = _format_feedback(
                    fb_rpm,
                    mid,
                    now,
                    last_valid,
                    "RPM" if mode == "speed" else unit,
                )
                motor_parts.append(
                    f"motor {mid}: {target_rpm:+6.1f} -> {fb_str}"
                )
                logger.scalar(
                    name=f"motor_{mid}/target_{unit}",
                    value=target_rpm,
                    step=step,
                )
                logger.scalar(
                    name=f"motor_{mid}/feedback_{unit}",
                    value=logged_rpm,
                    step=step,
                )
                logger.scalar(
                    name=f"motor_{mid}/feedback_age_s", value=age_s, step=step
                )
            logger.scalar(name="loop_freq_hz", value=real_freq, step=step)

            logger.info(
                f"t={t:6.2f}s  {real_freq:5.1f} Hz  |  "
                + "  |  ".join(motor_parts)
            )

        if mode == "speed":
            _decelerate_to_stop(actuator, specs, period)
        else:
            actuator.stop()


def main() -> None:
    """Parse arguments, build the actuator, and run the diagnostic."""
    parser = argparse.ArgumentParser(
        description="Hardware diagnostic for MyActuator CAN bus motors"
    )
    parser.add_argument(
        "--mode",
        choices=["speed", "current", "position"],
        default="speed",
        help="Reference units: RPM (speed), mA (current), rev (position).",
    )
    parser.add_argument(
        "--motor",
        type=parse_motor_spec,
        action="append",
        required=True,
        metavar="ID=BIAS[:AMPL[:FREQ]]",
        help=(
            "Motor spec: ID=BIAS[:AMPL[:FREQ_HZ]] in mode units. "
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
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the MyActuator config YAML (default: the copy next "
        "to this script's directory, so any working directory works).",
    )
    parser.add_argument(
        "--detect-channel",
        action="store_true",
        help="Auto-detect Kvaser CAN channel (overrides config)",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Do not attach the W&B handler (console output only).",
    )

    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error(
            "--seconds must be finite and non-negative (0 = indefinite)"
        )
    if not math.isfinite(args.rate_hz) or args.rate_hz <= 0:
        parser.error("--rate-hz must be finite and positive")
    specs: list[MotorSpec] = args.motor

    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`);
    # the atexit hook removes the record on every clean exit.
    track_current_process("diag:myactuator")
    config = load_local_config("myactuator", path=args.config)
    config["actuation_mode"] = args.mode

    if args.detect_channel:
        config["channel"] = int(
            resolve_device_or_exit(
                ActuatorMyActuator, "Kvaser CAN channel", channel=True
            )
        )

    # Override motor_ids so the actuator addresses exactly the motors under
    # test.
    config["motor_ids"] = [s.motor_id for s in specs]

    attach_wandb(
        "actuation_myactuator",
        {
            "motors": {
                s.motor_id: f"{s.bias_rpm}:{s.ampl_rpm}:{s.freq_hz}"
                for s in specs
            },
            "mode": args.mode,
            "seconds": args.seconds,
            "rate_hz": args.rate_hz,
        },
        enabled=not args.no_wandb,
    )

    actuator = None
    try:
        actuator = cast(
            ActuatorMyActuator,
            get_actuator(get_actuator_config_from_dict(config)),
        )
        run_actuation(specs, actuator, args.seconds, args.rate_hz)
    except ValueError as e:
        logger.error(f"Invalid actuation parameters: {e}")
        raise SystemExit(2) from e
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        if actuator is not None:
            try:
                actuator.stop()
            except Exception as e:
                logger.error(
                    f"Failed to stop the motors ({e!r}) -- they may still "
                    "be spinning."
                )
            # Explicitly release the CAN channel; stop() zeroes speed or
            # current, or halts position mode, but does not busOff/close
            # the Kvaser handle, so rapid re-runs would otherwise fail
            # to reopen it.
            try:
                actuator.close()
            except Exception as e:
                logger.error(
                    f"Failed to release the CAN channel ({e!r}) -- the next "
                    "run may fail to reopen it."
                )
        gg.finish()


if __name__ == "__main__":
    main()

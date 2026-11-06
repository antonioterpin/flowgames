"""MyActuator CAN-bus latency benchmark.

Drives the motors with per-motor sinusoids (same spec form as the
``actuation_myactuator`` diagnostic) and exercises the *high-level* actuator
API the real control loop uses -- ``apply()`` and ``get_feedback()`` -- to
surface problems where they actually bite, without reaching into the driver's
internals or adding synthetic polling:

- ``command_delay``: wall time of ``actuator.apply(...)`` -- the cost of
  putting all motors' command frames on the bus.
- ``feedback_read_delay``: wall time of ``actuator.get_feedback()`` -- the
  cost of reading the latest feedback the controller would observe.
- feedback health: how often ``get_feedback()`` returns NaN (a stale/missed
  reply, exactly what the controller sees) per motor, and how long each
  stale stretch lasts (measured from loop timestamps).

Everything is logged to W&B: per-motor targets/feedback in mode units
(RPM, mA, or revolutions), per-loop command_delay, feedback_read_delay,
and the stale stretches.

The loop is paced to ``--rate-hz`` because that is the real operating cadence
being benchmarked; the timed quantities are only the ``apply()`` /
``get_feedback()`` calls themselves, never the pacing.

Example (cylinders 1-3, +-150 RPM, a different frequency each):

    GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
        tests.hw_diagnostics.myactuator.actuation_myactuator_benchmark \
        --motor 1=0:150:0.5 --motor 2=0:150:1.0 --motor 3=0:150:2.0 \
        --seconds 30 --detect-channel
"""

import argparse
import math
import time
from statistics import mean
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
    log_delay_statistics,
    log_series,
    parse_motor_spec,
    resolve_device_or_exit,
    validate_motor_peaks,
    validate_ranges,
)

DEFAULT_CONFIG = default_config_path(
    __file__, "..", "configs", "myactuator.yaml"
)

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_myactuator_benchmark",
    scope="flowgames.hw_diagnostics",
    with_metrics=True,
)

# Histogram thresholds (seconds): a single-digit-ms delay is fine, so
# only >= 10 ms lands in the top bucket.
COMMAND_DELAY_RANGES = [0.001, 0.01]
FEEDBACK_READ_RANGES = [0.001, 0.01]


def build_actuator(
    args: argparse.Namespace, motor_ids: list[int]
) -> ActuatorMyActuator:
    """Load the config, optionally detect the channel, return the actuator."""
    config = load_local_config("myactuator", path=args.config)
    config["actuation_mode"] = args.mode

    if args.detect_channel:
        config["channel"] = int(
            resolve_device_or_exit(
                ActuatorMyActuator, "Kvaser CAN channel", channel=True
            )
        )

    config["motor_ids"] = motor_ids
    actuator = get_actuator(get_actuator_config_from_dict(config))
    return cast(ActuatorMyActuator, actuator)


def _command_for(
    specs: list[MotorSpec],
    t: float,
    max_speed: dict[int, float],
    position_bounds: dict[int, tuple[float, float]] | None = None,
) -> dict[int, float]:
    """Normalized per-motor sinusoid command at elapsed time ``t``."""
    command: dict[int, float] = {}
    for s in specs:
        if s.ampl_rpm != 0.0 and s.freq_hz > 0.0:
            rpm = s.bias_rpm + s.ampl_rpm * np.sin(2 * np.pi * s.freq_hz * t)
        else:
            rpm = s.bias_rpm
        if position_bounds:
            low, high = position_bounds[s.motor_id]
            command[s.motor_id] = 2 * (rpm - low) / (high - low) - 1
        else:
            command[s.motor_id] = rpm / max_speed[s.motor_id]
    return command


class FeedbackHealth:
    """Track per-motor stale (NaN) feedback observed via get_feedback()."""

    def __init__(self, motor_ids: list[int]) -> None:
        """Initialize per-motor stale counters and stretch trackers."""
        self.nan_loops = {mid: 0 for mid in motor_ids}
        self.stale_stretches: dict[int, list[float]] = {
            mid: [] for mid in motor_ids
        }
        self._stale_since: dict[int, float | None] = {
            mid: None for mid in motor_ids
        }

    def update(self, mid: int, fb_rpm: float, now: float) -> None:
        """Record whether this motor's latest feedback is fresh or stale."""
        stale_since = self._stale_since[mid]
        if math.isnan(fb_rpm):
            self.nan_loops[mid] += 1
            if stale_since is None:
                self._stale_since[mid] = now
        elif stale_since is not None:
            self.stale_stretches[mid].append(now - stale_since)
            self._stale_since[mid] = None

    def close(self, now: float) -> None:
        """Close any still-open stale stretch at the end of the run."""
        for mid, since in self._stale_since.items():
            if since is not None:
                self.stale_stretches[mid].append(now - since)
                self._stale_since[mid] = None


def _log_loop(
    specs: list[MotorSpec],
    command: dict[int, float],
    feedback: np.ndarray,
    max_speed: dict[int, float],
    health: FeedbackHealth,
    cmd_delay: float,
    fb_delay: float,
    now: float,
    step: int,
    unit: str = "rpm",
    position_bounds: dict[int, tuple[float, float]] | None = None,
) -> str:
    """Log tracking + the two call delays; return a console line."""
    logger.scalar(name="command_delay_ms", value=cmd_delay * 1000, step=step)
    logger.scalar(
        name="feedback_read_delay_ms", value=fb_delay * 1000, step=step
    )
    parts: list[str] = []
    for i, s in enumerate(specs):
        mid = s.motor_id
        target = command[mid] * max_speed[mid]
        if position_bounds:
            low, high = position_bounds[mid]
            target = (low + (command[mid] + 1) / 2 * (high - low)) % 1.0
        fb = float(feedback[i]) if i < len(feedback) else float("nan")
        health.update(mid, fb, now)
        fb_str = f"{fb:+6.1f}" if not math.isnan(fb) else "  NaN "
        parts.append(f"m{mid}:{target:+6.1f}->{fb_str}")
        logger.scalar(
            name=f"motor_{mid}/target_{unit}", value=target, step=step
        )
        logger.scalar(name=f"motor_{mid}/feedback_{unit}", value=fb, step=step)
    return "  ".join(parts)


def _report(motor_ids: list[int], health: FeedbackHealth) -> None:
    """Log per-motor feedback-loss summary (stale loops + stale stretches)."""
    logger.info("=== Feedback health (via get_feedback) ===")
    for mid in motor_ids:
        stretches = health.stale_stretches[mid]
        nan_loops = health.nan_loops[mid]
        if not stretches:
            logger.info(f"motor {mid}: no stale feedback ({nan_loops} NaN)")
            continue
        logger.info(
            f"motor {mid}: {nan_loops} NaN loops in {len(stretches)} stale "
            f"stretch(es) -- max {max(stretches) * 1000:.0f} ms, "
            f"mean {mean(stretches) * 1000:.0f} ms"
        )
        log_series(
            logger,
            f"stale_stretch_ms_motor_{mid}",
            [dur * 1000 for dur in stretches],
        )


def _decelerate_to_stop(
    actuator: ActuatorMyActuator, period: float, hold_s: float = 0.5
) -> None:
    """Hold a sustained zero-speed command so the motors actually halt."""
    logger.info("Decelerating motors to a stop...")
    zero = {mid: 0.0 for mid in actuator.motor_ids}
    hold_until = time.perf_counter() + hold_s
    while time.perf_counter() < hold_until:
        actuator.apply(zero)
        time.sleep(period)


# Keep mode-specific scaling and benchmark cleanup in one lifecycle.
def run_benchmark(  # noqa: PLR0915
    args: argparse.Namespace,
    actuator: ActuatorMyActuator,
    specs: list[MotorSpec],
) -> None:
    """Drive the sinusoids and time the high-level apply/get_feedback calls."""
    # config.__post_init__ normalizes both fields to concrete per-motor
    # tuples; the declared (caller-permissive) config types do not capture
    # that, so narrow them here.
    cfg = actuator.config
    max_speed: dict[int, float] = dict(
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
        max_speed = dict(zip(actuator.motor_ids, currents))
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
        validate_motor_peaks(specs, max_speed)
    else:
        for spec in specs:
            low, high = (
                position_bounds[spec.motor_id]
                if mode == "position"
                else (-max_speed[spec.motor_id], max_speed[spec.motor_id])
            )
            if (
                spec.bias_rpm - abs(spec.ampl_rpm) < low
                or spec.bias_rpm + abs(spec.ampl_rpm) > high
            ):
                raise ValueError(
                    f"Motor {spec.motor_id}: reference exceeds {mode} "
                    f"bounds [{low}, {high}]."
                )
    period = 1.0 / args.rate_hz
    cmd_delays: list[float] = []
    fb_delays: list[float] = []
    health = FeedbackHealth(actuator.motor_ids)

    logger.info(
        f"Benchmark | motors={actuator.motor_ids} | "
        f"{args.seconds}s @ {args.rate_hz} Hz"
    )

    now = time.perf_counter()
    with gg.GracefulShutdown() as g:
        # pace to the real control cadence
        pace = PacedLoop(args.rate_hz)
        t0 = pace.t0
        end_time = t0 + args.seconds
        step = 0
        while not g.stop and time.perf_counter() < end_time:
            if not pace.ready():
                continue
            now = time.perf_counter()
            t = now - t0
            command = _command_for(specs, t, max_speed, position_bounds)

            tc = time.perf_counter()
            actuator.apply(command)
            cmd_delays.append(time.perf_counter() - tc)

            tf = time.perf_counter()
            feedback = actuator.get_feedback()
            fb_delays.append(time.perf_counter() - tf)

            line = _log_loop(
                specs,
                command,
                feedback,
                max_speed,
                health,
                cmd_delays[-1],
                fb_delays[-1],
                now,
                step,
                unit,
                position_bounds,
            )
            logger.info(
                f"t={t:6.2f}s  apply={cmd_delays[-1] * 1000:5.2f}ms  "
                f"read={fb_delays[-1] * 1000:6.3f}ms  {line}"
            )
            step += 1
        health.close(now)

    if mode == "speed":
        _decelerate_to_stop(actuator, period)
    else:
        actuator.stop()

    log_delay_statistics(
        logger,
        title="Command delay -- apply() for all motors",
        delays=cmd_delays,
        ranges=COMMAND_DELAY_RANGES,
        metric_name="command_delay_ms_summary",
    )
    log_delay_statistics(
        logger,
        title="Feedback read delay -- get_feedback()",
        delays=fb_delays,
        ranges=FEEDBACK_READ_RANGES,
        metric_name="feedback_read_delay_ms_summary",
    )
    _report(actuator.motor_ids, health)


def main() -> None:
    """Parse arguments, build the actuator, and run the benchmark."""
    parser = argparse.ArgumentParser(
        description="MyActuator CAN-bus latency benchmark (all motors).",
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
        help="Per-motor sinusoid in mode units; repeat for each motor.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=30.0,
        help="Run duration in seconds (default: 30).",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=30.0,
        help="Command loop rate in Hz (default: 30).",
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
        help="Auto-detect the Kvaser CAN channel (overrides config).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Do not attach the W&B handler (console output only).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if not math.isfinite(args.rate_hz) or args.rate_hz <= 0:
        parser.error("--rate-hz must be finite and positive")
    specs: list[MotorSpec] = args.motor

    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`);
    # the atexit hook removes the record on every clean exit.
    track_current_process("diag:myactuator_benchmark")
    validate_ranges(COMMAND_DELAY_RANGES)
    validate_ranges(FEEDBACK_READ_RANGES)
    attach_wandb(
        "actuation_myactuator_benchmark",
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

    actuator = build_actuator(args, [s.motor_id for s in specs])
    try:
        run_benchmark(args, actuator, specs)
    finally:
        try:
            actuator.stop()
        except Exception as e:
            logger.error(
                f"Failed to stop the motors ({e!r}) -- they may still be "
                "spinning."
            )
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

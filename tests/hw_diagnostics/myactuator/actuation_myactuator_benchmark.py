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

Everything is logged to W&B: per-motor target/feedback RPM, per-loop
command_delay, feedback_read_delay, and the stale stretches.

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
import datetime
import math
import os
import time
from dataclasses import dataclass
from statistics import mean, median, stdev
from typing import cast

import goggles as gg
import numpy as np

from flowgames.actuation import get_actuator, get_actuator_config_from_dict
from flowgames.actuation.hw import ActuatorMyActuator
from flowgames.settings import WANDB_PROJECT

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_myactuator_benchmark",
    scope="flowgames.hw_diagnostics.actuation_myactuator_benchmark",
    with_metrics=True,
)

gg.attach(
    gg.ConsoleHandler(name="flowgames.console", level=gg.INFO),
    scopes=["flowgames"],
)

# Histogram thresholds (seconds), kept relaxed like the Maxon benchmark: a
# single-digit-ms delay is fine, so only >= 10 ms lands in the top bucket.
COMMAND_DELAY_RANGES = [0.001, 0.01]
FEEDBACK_READ_RANGES = [0.001, 0.01]


@dataclass
class MotorSpec:
    """Per-motor sinusoid: ``bias + ampl * sin(2*pi*freq*t)`` in RPM."""

    motor_id: int
    bias_rpm: float
    ampl_rpm: float = 0.0
    freq_hz: float = 0.0


def parse_motor_spec(item: str) -> MotorSpec:
    """Parse 'ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]]' into a MotorSpec."""
    if "=" not in item:
        raise argparse.ArgumentTypeError(
            "Expected MOTOR_ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]], "
            "e.g. 1=60 or 1=0:150:0.5"
        )
    motor_s, rest = item.split("=", 1)
    parts = rest.split(":")
    try:
        return MotorSpec(
            motor_id=int(motor_s),
            bias_rpm=float(parts[0]),
            ampl_rpm=float(parts[1]) if len(parts) > 1 else 0.0,
            freq_hz=float(parts[2]) if len(parts) > 2 else 0.0,
        )
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Invalid motor spec '{item}': {e}"
        ) from e


def validate_ranges(ranges: list[float]) -> None:
    """Raise ValueError if delay ranges are not sorted in ascending order."""
    if ranges != sorted(ranges):
        raise ValueError(
            f"Delay ranges must be sorted in ascending order. Got: {ranges}"
        )


def classify_delays(delays: list[float], ranges: list[float]) -> list[int]:
    """Bin delays into buckets defined by the given threshold ranges."""
    counters = [0] * (len(ranges) + 1)
    for delay in delays:
        idx = len(ranges)
        for i, threshold in enumerate(ranges):
            if delay < threshold:
                idx = i
                break
        counters[idx] += 1
    return counters


def log_delay_statistics(
    *,
    title: str,
    delays: list[float],
    ranges: list[float],
    metric_name: str,
) -> None:
    """Log delay stats + range distribution; emit a W&B scalar per sample."""
    logger.info("\n")
    logger.info(f"=== {title} ===")
    logger.info(f"Total measurements: {len(delays)}")
    if not delays:
        logger.info("No measurements recorded.")
        return

    logger.info(f"Min: {min(delays) * 1000:.3f} ms")
    logger.info(f"Max: {max(delays) * 1000:.3f} ms")
    logger.info(f"Mean: {mean(delays) * 1000:.3f} ms")
    logger.info(f"Median: {median(delays) * 1000:.3f} ms")
    std_ms = (stdev(delays) if len(delays) > 1 else 0.0) * 1000
    logger.info(f"Std dev: {std_ms:.3f} ms")

    counters = classify_delays(delays, ranges)
    logger.info("--- Range distribution ---")
    for i, threshold in enumerate(ranges):
        if i == 0:
            logger.info(f"  < {threshold * 1000:.3f} ms: {counters[i]}")
        else:
            logger.info(
                f"  [{ranges[i - 1] * 1000:.3f}, "
                f"{threshold * 1000:.3f}) ms: {counters[i]}"
            )
    logger.info(f"  >= {ranges[-1] * 1000:.3f} ms: {counters[-1]}")

    for idx, delay in enumerate(delays):
        logger.scalar(name=metric_name, value=delay * 1000, step=idx)


def build_actuator(
    args: argparse.Namespace, motor_ids: list[int]
) -> ActuatorMyActuator:
    """Load the config, optionally detect the channel, return the actuator."""
    config_path = os.path.normpath(
        os.path.join(
            os.path.dirname(__file__), "..", "configs", "myactuator.yaml"
        )
    )
    config = gg.load_configuration(config_path)

    if args.detect_channel:
        channels = ActuatorMyActuator.detect_port()
        if not channels:
            logger.error("No Kvaser CAN device detected.")
            gg.finish()
            raise SystemExit(1)
        config["channel"] = int(channels[0])
        logger.info(f"Detected Kvaser channel: {channels[0]}")

    config["motor_ids"] = motor_ids
    actuator = get_actuator(get_actuator_config_from_dict(config))
    return cast(ActuatorMyActuator, actuator)


def setup_wandb(args: argparse.Namespace, specs: list[MotorSpec]) -> None:
    """Attach a W&B handler tagged with the run parameters."""
    motors = {
        s.motor_id: f"{s.bias_rpm}:{s.ampl_rpm}:{s.freq_hz}" for s in specs
    }
    gg.attach(
        gg.WandBHandler(
            project=WANDB_PROJECT,
            config={
                "experiment": "actuation_myactuator_benchmark",
                "motors": str(motors),
                "seconds": str(args.seconds),
                "rate_hz": str(args.rate_hz),
                "run": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
            },
        ),
        scopes=["flowgames"],
    )


def _command_for(
    specs: list[MotorSpec], t: float, max_speed: dict[int, float]
) -> dict[int, float]:
    """Normalized per-motor sinusoid command at elapsed time ``t``."""
    command: dict[int, float] = {}
    for s in specs:
        if s.ampl_rpm != 0.0 and s.freq_hz > 0.0:
            rpm = s.bias_rpm + s.ampl_rpm * np.sin(2 * np.pi * s.freq_hz * t)
        else:
            rpm = s.bias_rpm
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
        fb = float(feedback[i]) if i < len(feedback) else float("nan")
        health.update(mid, fb, now)
        fb_str = f"{fb:+6.1f}" if not math.isnan(fb) else "  NaN "
        parts.append(f"m{mid}:{target:+6.1f}->{fb_str}")
        logger.scalar(name=f"motor_{mid}/target_rpm", value=target, step=step)
        logger.scalar(name=f"motor_{mid}/feedback_rpm", value=fb, step=step)
    return "  ".join(parts)


def _report(motor_ids: list[int], health: FeedbackHealth) -> None:
    """Log per-motor feedback-loss summary (stale loops + stale stretches)."""
    logger.info("\n")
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
        for idx, dur in enumerate(stretches):
            logger.scalar(
                name=f"stale_stretch_ms_motor_{mid}",
                value=dur * 1000,
                step=idx,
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


def run_benchmark(
    args: argparse.Namespace,
    actuator: ActuatorMyActuator,
    specs: list[MotorSpec],
) -> None:
    """Drive the sinusoids and time the high-level apply/get_feedback calls."""
    cfg = actuator.config
    max_speed: dict[int, float] = dict(
        zip(
            cfg.motor_ids,  # pyright: ignore[reportArgumentType]
            cfg.max_actuation_speed,  # pyright: ignore[reportArgumentType]
        )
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
        t0 = time.perf_counter()
        end_time = t0 + args.seconds
        next_tick = t0
        step = 0
        while not g.stop and time.perf_counter() < end_time:
            now = time.perf_counter()
            if now < next_tick:  # pace to the real control cadence
                time.sleep(1e-4)
                continue
            next_tick += period
            t = now - t0
            command = _command_for(specs, t, max_speed)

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
            )
            print(
                f"t={t:6.2f}s  apply={cmd_delays[-1] * 1000:5.2f}ms  "
                f"read={fb_delays[-1] * 1000:6.3f}ms  {line}"
            )
            step += 1
        health.close(now)

    _decelerate_to_stop(actuator, period)

    validate_ranges(COMMAND_DELAY_RANGES)
    validate_ranges(FEEDBACK_READ_RANGES)
    log_delay_statistics(
        title="Command delay -- apply() for all motors",
        delays=cmd_delays,
        ranges=COMMAND_DELAY_RANGES,
        metric_name="command_delay_ms_summary",
    )
    log_delay_statistics(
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
        "--motor",
        type=parse_motor_spec,
        action="append",
        required=True,
        metavar="ID=BIAS[:AMPL[:FREQ]]",
        help="Per-motor sinusoid spec; repeat for each motor.",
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
    specs: list[MotorSpec] = args.motor

    if not args.no_wandb:
        setup_wandb(args, specs)

    actuator = build_actuator(args, [s.motor_id for s in specs])
    try:
        run_benchmark(args, actuator, specs)
    finally:
        try:
            actuator.stop()
        finally:
            actuator.close()
            gg.finish()


if __name__ == "__main__":
    main()

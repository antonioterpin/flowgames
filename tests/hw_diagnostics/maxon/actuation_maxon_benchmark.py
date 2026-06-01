"""Maxon actuation benchmark diagnostics."""

import argparse
import datetime
import threading
import time
from statistics import mean, median, stdev
from typing import cast

import goggles as gg
import numpy as np
from serial import SerialException

from flowgames.actuation.actuator import (
    get_actuator,
    get_actuator_config_from_dict,
)
from flowgames.actuation.hw.maxon.actuator import ActuatorMaxon
from flowgames.settings import WANDB_PROJECT

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_maxon_diagnostics_merged",
    scope="flowgames.hw_diagnostics.actuation_maxon_diagnostics_merged",
    with_metrics=True,
)

gg.attach(
    gg.ConsoleHandler(
        name="flowgames.console",
        level=gg.INFO,
    ),
    scopes=["flowgames"],
)

COMMAND_DELAY_RANGES = [0.0001, 0.008]
FEEDBACK_DELAY_RANGES = [0.001, 0.01]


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
    """Log delay stats and range distribution; emit WandB scalars."""
    logger.info("\n\n")
    logger.info(f"=== {title} ===")
    logger.info(f"Total measurements: {len(delays)}")

    if not delays:
        return

    min_delay = min(delays)
    max_delay = max(delays)
    mean_delay = mean(delays)
    median_delay = median(delays)
    stdev_delay = stdev(delays) if len(delays) > 1 else 0.0

    logger.info(f"Min delay: {min_delay * 1000:.6f} ms")
    logger.info(f"Max delay: {max_delay * 1000:.6f} ms")
    logger.info(f"Mean delay: {mean_delay * 1000:.6f} ms")
    logger.info(f"Median delay: {median_delay * 1000:.6f} ms")
    logger.info(f"Std dev: {stdev_delay * 1000:.6f} ms")

    counters = classify_delays(delays, ranges)
    logger.info("\n\n")
    logger.info("=== Delay Range Distribution ===")
    for i, threshold in enumerate(ranges):
        if i == 0:
            logger.info(f"  < {threshold * 1000:.6f} ms: {counters[i]}")
        else:
            logger.info(
                f"  [{ranges[i - 1] * 1000:.6f}, {threshold * 1000:.6f}) ms: {counters[i]}"
            )
    logger.info(f"  >= {ranges[-1] * 1000:.6f} ms: {counters[-1]}")

    logger.info("\n\n")
    logger.info(f"=== Logging {metric_name} to WandB ===")
    for idx, delay in enumerate(delays):
        logger.scalar(name=metric_name, value=delay * 1000, step=idx)


def log_feedback_statistics(
    *,
    feedback_values: list[float],
    actuation_mode: str,
    units: str,
) -> None:
    """Log feedback value summary statistics and emit WandB scalars."""
    logger.info("\n\n")
    logger.info("=== Feedback Value Statistics ===")
    logger.info(f"Total feedback measurements: {len(feedback_values)}")

    if not feedback_values:
        return

    min_feedback = min(feedback_values)
    max_feedback = max(feedback_values)
    mean_feedback = mean(feedback_values)
    median_feedback = median(feedback_values)
    stdev_feedback = stdev(feedback_values) if len(feedback_values) > 1 else 0.0

    logger.info(f"Min feedback: {min_feedback:.6f}")
    logger.info(f"Max feedback: {max_feedback:.6f}")
    logger.info(f"Mean feedback: {mean_feedback:.6f}")
    logger.info(f"Median feedback: {median_feedback:.6f}")
    logger.info(f"Std dev: {stdev_feedback:.6f}")

    logger.info("\n\n")
    logger.info("=== Logging feedback values to WandB ===")
    for idx, feedback in enumerate(feedback_values):
        value = (
            feedback if actuation_mode != "position" else feedback * 2 * np.pi
        )
        logger.scalar(name=f"feedback_value_{units}", value=value, step=idx)


def command_value(profile: str, freq_hz: float, elapsed_s: float) -> float:
    """Return a normalized command value for the profile at elapsed time."""
    if profile == "constant":
        return 1.0
    if profile == "sinusoid":
        return float(np.sin(2 * np.pi * freq_hz * elapsed_s))
    raise ValueError(f"Unsupported command profile: {profile}")


def command_worker(
    actuator: ActuatorMaxon,
    profile: str,
    freq_hz: float,
    rate_hz: float,
    stop_event: threading.Event,
) -> None:
    """Send commands to the actuator at a fixed rate until stop_event is set."""
    period = 1.0 / rate_hz
    next_tick = time.perf_counter()
    t0 = time.perf_counter()

    while not stop_event.is_set():
        now = time.perf_counter()
        if now < next_tick:
            time.sleep(1e-5)
            continue

        next_tick += period
        value = command_value(profile, freq_hz, time.perf_counter() - t0)
        try:
            actuator.apply({actuator.NodeID: value})
        except SerialException as exc:
            logger.warning(
                f"Failed to send command in background thread: {exc}"
            )


def configure_actuator_limits(
    config: dict, actuation_mode: str, max_value: float
) -> str:
    """Set actuation limits in config and return the units string."""
    config["actuation_mode"] = actuation_mode
    if actuation_mode == "speed":
        config["max_actuation_speed"] = max_value
        return "rpm"
    if actuation_mode == "current":
        config["max_actuation_current"] = max_value
        return "mA"
    if actuation_mode == "position":
        config["position_min"] = 0
        config["position_max"] = max_value
        return "radians"
    raise ValueError(f"Unsupported actuation mode: {actuation_mode}")


def build_actuator(args: argparse.Namespace) -> tuple[ActuatorMaxon, str]:
    """Load config, optionally detect port, return an actuator with units."""
    config = gg.load_configuration("tests/hw_diagnostics/configs/maxon.yaml")

    if args.detect_port:
        ports = ActuatorMaxon.detect_port()
        if not ports:
            logger.error("No Maxon USB device detected.")
            gg.finish()
            raise SystemExit(1)
        config["port"] = ports[0]
        logger.info(f"Detected Maxon device on port: {config['port']}")

    units = configure_actuator_limits(
        config, args.actuation_mode, args.max_value
    )

    try:
        actuator = get_actuator(get_actuator_config_from_dict(config))
    except SerialException as exc:
        logger.error(f"Failed to initialize Maxon actuator: {exc}")
        raise

    return cast(ActuatorMaxon, actuator), units


def setup_wandb(args: argparse.Namespace) -> None:
    """Attach a WandB handler configured with the current run parameters."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    gg.attach(
        gg.WandBHandler(
            project=WANDB_PROJECT,
            config={
                "experiment": "actuation_maxon_diagnostics_merged",
                "mode": args.mode,
                "total_measurements": str(args.total_measurements),
                "actuation_mode": args.actuation_mode,
                "max_value": str(args.max_value),
                "delay_between_iterations": str(args.delay),
                "command_profile": args.command_profile,
                "command_frequency_hz": str(args.command_freq),
                "command_rate_hz": str(args.command_rate),
                "rpm": str(args.rpm),
                "run": timestamp,
            },
        ),
        scopes=["flowgames"],
    )


def run_command_delay(
    args: argparse.Namespace, actuator: ActuatorMaxon
) -> None:
    """Measure and log the latency of actuator.apply() calls."""
    validate_ranges(COMMAND_DELAY_RANGES)

    logger.info("Starting Maxon command delay measurement.")
    logger.info(f"Actuation mode: {args.actuation_mode}")
    logger.info(f"Max value: {args.max_value}")
    logger.info(f"Command profile: {args.command_profile}")
    logger.info(f"Command frequency: {args.command_freq} Hz")
    logger.info(f"Delay between iterations: {args.delay} s")
    logger.info(f"Delay ranges (seconds): {COMMAND_DELAY_RANGES}")

    delays: list[float] = []
    start_time = time.perf_counter()

    try:
        for idx in range(args.total_measurements):
            value = command_value(
                args.command_profile,
                args.command_freq,
                time.perf_counter() - start_time,
            )
            try:
                t0 = time.perf_counter()
                actuator.apply({actuator.NodeID: value})
                delay = time.perf_counter() - t0
            except SerialException as exc:
                logger.warning(f"Failed to send command: {exc}")
                continue

            delays.append(delay)

            if args.verbose:
                logger.info(
                    f"Command value: {value:.6f}, Delay: {delay * 1000:.6f} ms"
                )

            if args.delay > 0:
                time.sleep(args.delay)

        logger.info(
            f"Reached {args.total_measurements} measurements, stopping."
        )
    except KeyboardInterrupt:
        logger.info(
            "Stopping Maxon command delay measurement (KeyboardInterrupt)."
        )
    finally:
        try:
            actuator.apply({actuator.NodeID: 0.0})
            logger.info("Motor stopped.")
        except Exception as exc:
            logger.warning(f"Failed to stop motor: {exc}")

        log_delay_statistics(
            title="Command Delay Statistics",
            delays=delays,
            ranges=COMMAND_DELAY_RANGES,
            metric_name="command_delay_ms",
        )


def run_feedback_delay(
    args: argparse.Namespace, actuator: ActuatorMaxon
) -> None:
    """Measure and log the latency of actuator.get_feedback() calls."""
    validate_ranges(FEEDBACK_DELAY_RANGES)

    if args.rpm != 0:
        if args.actuation_mode != "speed":
            raise ValueError("--rpm is only valid when--actuation-mode=speed")
        normalized_speed = args.rpm / float(actuator.max_actuation_speed)
        try:
            actuator.apply({actuator.NodeID: normalized_speed})
            logger.info(
                f"Motor set to {args.rpm} RPM (normalized: {normalized_speed:.4f})"
            )
        except SerialException as exc:
            logger.error(f"Failed to set motor speed: {exc}")
            raise

    logger.info("Starting Maxon feedback delay measurement.")
    logger.info(f"Actuation mode: {args.actuation_mode}")
    logger.info(f"RPM preset: {args.rpm}")
    logger.info(f"Delay between iterations: {args.delay} s")
    logger.info(f"Delay ranges (seconds): {FEEDBACK_DELAY_RANGES}")

    delays: list[float] = []
    feedback_values: list[float] = []

    try:
        for _ in range(args.total_measurements):
            if args.delay > 0:
                time.sleep(args.delay)

            t0 = time.perf_counter()
            try:
                feedback = actuator.get_feedback()
            except SerialException as exc:
                logger.warning(f"Failed to get feedback: {exc}")
                continue
            delay = time.perf_counter() - t0
            delays.append(delay)

            if len(feedback) > 0:
                feedback_values.append(feedback[0])

            if args.verbose:
                logger.info(
                    f"Feedback: {feedback}, Delay: {delay * 1000:.6f} ms"
                )

        logger.info(
            f"Reached {args.total_measurements} measurements, stopping."
        )
    except KeyboardInterrupt:
        logger.info(
            "Stopping Maxon feedback delay measurement (KeyboardInterrupt)."
        )
    finally:
        try:
            actuator.apply({actuator.NodeID: 0.0})
            logger.info("Motor stopped.")
        except Exception as exc:
            logger.warning(f"Failed to stop motor: {exc}")

        log_delay_statistics(
            title="Feedback Delay Statistics",
            delays=delays,
            ranges=FEEDBACK_DELAY_RANGES,
            metric_name="feedback_delay_ms",
        )


def run_measurement(
    args: argparse.Namespace, actuator: ActuatorMaxon, units: str
) -> None:
    """Measure feedback-read latency with optional background commands."""
    validate_ranges(FEEDBACK_DELAY_RANGES)

    stop_event = threading.Event()
    command_thread = None

    logger.info("Starting Maxon measurement.")
    logger.info(f"Actuation mode: {args.actuation_mode}")
    logger.info(f"Max value: {args.max_value}")
    logger.info(f"Delay between iterations: {args.delay} s")
    logger.info(f"Delay ranges (seconds): {FEEDBACK_DELAY_RANGES}")

    if args.command_profile == "none":
        logger.info("No commanding: measurement only (feedback reading only).")
    else:
        logger.info(
            f"Background command profile: {args.command_profile}, "
            f"command frequency: {args.command_freq} Hz, command rate: {args.command_rate} Hz"
        )
        command_thread = threading.Thread(
            target=command_worker,
            args=(
                actuator,
                args.command_profile,
                args.command_freq,
                args.command_rate,
                stop_event,
            ),
            daemon=True,
        )
        command_thread.start()
        logger.info("Background command thread started.")
        time.sleep(2.0)

    delays: list[float] = []
    feedback_values: list[float] = []

    try:
        for _ in range(args.total_measurements):
            t0 = time.perf_counter()
            try:
                feedback = actuator.get_feedback()
            except SerialException as exc:
                logger.warning(f"Failed to get feedback: {exc}")
                if args.delay > 0:
                    time.sleep(args.delay)
                continue

            delay = time.perf_counter() - t0
            delays.append(delay)

            if len(feedback) > 0:
                feedback_values.append(feedback[0])

            if args.verbose:
                display_feedback = feedback[0] if len(feedback) > 0 else 0.0
                logger.info(
                    f"Feedback: {display_feedback:.6f}, Delay: {delay * 1000:.6f} ms"
                )

            if args.delay > 0:
                time.sleep(args.delay)

        logger.info(
            f"Reached {args.total_measurements} measurements, stopping."
        )
    except KeyboardInterrupt:
        logger.info("Stopping Maxon measurement (KeyboardInterrupt).")
    finally:
        if command_thread is not None:
            stop_event.set()
            command_thread.join(timeout=2.0)
            logger.info("Command thread stopped.")

        try:
            actuator.apply({actuator.NodeID: 0.0})
            logger.info("Motor stopped.")
        except Exception as exc:
            logger.warning(f"Failed to stop motor: {exc}")

        log_delay_statistics(
            title="Measurement Delay Statistics",
            delays=delays,
            ranges=FEEDBACK_DELAY_RANGES,
            metric_name="measurement_delay_ms",
        )
        log_feedback_statistics(
            feedback_values=feedback_values,
            actuation_mode=args.actuation_mode,
            units=units,
        )


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line arguments for the benchmark."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        choices=["command_delay", "feedback_delay", "measurement"],
        default="measurement",
        help="Diagnostic mode to run.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    parser.add_argument(
        "--total-measurements",
        type=int,
        default=15000,
        help="Number of iterations to record before stopping.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between iterations.",
    )
    parser.add_argument(
        "--actuation-mode",
        type=str,
        choices=["speed", "current", "position"],
        default="speed",
        help="Actuation mode.",
    )
    parser.add_argument(
        "--max-value",
        type=float,
        default=150.0,
        help="Mode-dependent max value: RPM, mA, or max position.",
    )
    parser.add_argument(
        "--command-profile",
        type=str,
        choices=["none", "constant", "sinusoid"],
        default="none",
        help=(
            "Command profile. command_delay uses this directly in the main loop. "
            "measurement uses it for the optional background command thread."
        ),
    )
    parser.add_argument(
        "--command-freq",
        type=float,
        default=10.0,
        help="Frequency in Hz for sinusoidal commands.",
    )
    parser.add_argument(
        "--command-rate",
        type=float,
        default=30.0,
        help="Command send rate in Hz for background measurement mode.",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=0.0,
        help="Fixed speed preset for feedback_delay mode; applied once before reading feedback.",
    )
    parser.add_argument(
        "--detect-port",
        action="store_true",
        help="Detect the port automatically.",
    )
    args = parser.parse_args()

    if args.command_rate <= 0:
        raise ValueError("--command-rate must be > 0")
    if args.command_profile == "sinusoid" and args.command_freq < 0:
        raise ValueError("--command-freq must be >= 0")
    if (
        args.mode == "measurement"
        and args.command_profile == "sinusoid"
        and args.command_freq == 0
    ):
        raise ValueError(
            "Use--command-profile constant instead of sinusoid with 0 Hz"
        )
    if args.mode == "command_delay" and args.command_profile == "none":
        args.command_profile = "sinusoid"
    if args.mode == "feedback_delay" and args.command_profile != "none":
        logger.warning("Ignoring--command-profile in feedback_delay mode.")
        args.command_profile = "none"

    return args


if __name__ == "__main__":
    args = parse_args()
    setup_wandb(args)
    actuator, units = build_actuator(args)

    try:
        if args.mode == "command_delay":
            run_command_delay(args, actuator)
        elif args.mode == "feedback_delay":
            run_feedback_delay(args, actuator)
        elif args.mode == "measurement":
            run_measurement(args, actuator, units)
        else:
            raise ValueError(f"Unsupported mode: {args.mode}")
    finally:
        gg.finish()

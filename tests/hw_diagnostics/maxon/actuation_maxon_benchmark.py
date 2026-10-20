"""Maxon actuation benchmark diagnostics."""

import argparse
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
from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from tests.hw_diagnostics._harness import (
    PacedLoop,
    attach_wandb,
    default_config_path,
    load_local_config,
    log_delay_statistics,
    log_series,
    resolve_device_or_exit,
    validate_ranges,
)

DEFAULT_CONFIG = default_config_path(
    __file__,
    "..",
    "..",
    "..",
    "src",
    "experiments",
    "shared",
    "configs",
    "maxon.yaml",
)

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_maxon_benchmark",
    scope="flowgames.hw_diagnostics",
    with_metrics=True,
)

COMMAND_DELAY_RANGES = [0.0001, 0.008]
FEEDBACK_DELAY_RANGES = [0.001, 0.01]


def log_feedback_statistics(
    *,
    feedback_values: list[float],
    actuation_mode: str,
    units: str,
) -> None:
    """Log feedback value summary statistics and emit WandB scalars."""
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

    values = [
        (fb if actuation_mode != "position" else fb * 2 * np.pi)
        for fb in feedback_values
    ]
    log_series(logger, f"feedback_value_{units}", values)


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
    pace = PacedLoop(rate_hz)

    while not stop_event.is_set():
        if not pace.ready():
            continue

        value = command_value(profile, freq_hz, time.perf_counter() - pace.t0)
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
    config = load_local_config(
        "maxon", path=args.config, require=("epos_library_path",)
    )

    if args.detect_port:
        config["port"] = resolve_device_or_exit(
            ActuatorMaxon, "Maxon USB device"
        )

    units = configure_actuator_limits(
        config, args.actuation_mode, args.max_value
    )

    try:
        actuator = get_actuator(get_actuator_config_from_dict(config))
    except SerialException as exc:
        logger.error(f"Failed to initialize Maxon actuator: {exc}")
        raise

    return cast(ActuatorMaxon, actuator), units


def _stop_motor(actuator: ActuatorMaxon) -> None:
    """Zero the motor command; log (never swallow) a failure to do so."""
    try:
        actuator.apply({actuator.NodeID: 0.0})
        logger.info("Motor stopped.")
    except Exception as exc:
        logger.error(
            f"Failed to stop motor ({exc!r}) -- it may still be spinning."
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
        # Teardown only -- the (W&B-replaying) statistics are logged after
        # the safe-off, not inside it.
        _stop_motor(actuator)

    log_delay_statistics(
        logger,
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
                f"Motor set to {args.rpm} RPM (normalized:"
                f" {normalized_speed:.4f})"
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
        _stop_motor(actuator)

    log_delay_statistics(
        logger,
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
            f"Background command profile: {args.command_profile}, command"
            f" frequency: {args.command_freq} Hz, command rate:"
            f" {args.command_rate} Hz"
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
                    f"Feedback: {display_feedback:.6f}, Delay:"
                    f" {delay * 1000:.6f} ms"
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

        _stop_motor(actuator)

    log_delay_statistics(
        logger,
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
            "Command profile. command_delay uses this directly in the main"
            " loop. measurement uses it for the optional background command"
            " thread."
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
        help=(
            "Fixed speed preset for feedback_delay mode; applied once before"
            " reading feedback."
        ),
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=(
            "Path to the Maxon config YAML (default: the copy next to "
            "this script's directory, so any working directory works)."
        ),
    )
    parser.add_argument(
        "--detect-port",
        action="store_true",
        help="Detect the port automatically.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Do not attach the W&B handler (console output only).",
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


def main() -> None:
    """Parse arguments, build the actuator, and run the selected mode."""
    args = parse_args()
    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`);
    # the atexit hook removes the record on every clean exit.
    track_current_process("diag:maxon_benchmark")
    attach_wandb(
        "actuation_maxon_benchmark",
        {
            "mode": args.mode,
            "total_measurements": args.total_measurements,
            "actuation_mode": args.actuation_mode,
            "max_value": args.max_value,
            "delay_between_iterations": args.delay,
            "command_profile": args.command_profile,
            "command_frequency_hz": args.command_freq,
            "command_rate_hz": args.command_rate,
            "rpm": args.rpm,
        },
        enabled=not args.no_wandb,
    )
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


if __name__ == "__main__":
    main()

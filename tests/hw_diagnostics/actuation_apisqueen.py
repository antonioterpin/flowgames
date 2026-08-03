r"""Command line interface to test sinusoidal actuation of Apisqueen motors.

Commands the 3 Apisqueen propellers with sinusoidal or constant speed profiles.
Useful for verifying serial communication.
"""

import argparse
import time
from typing import cast

import goggles as gg
import numpy as np
import serial

from flowgames.actuation import get_actuator, get_actuator_config_from_dict
from flowgames.actuation.hw import ActuatorApisqueen
from tests.hw_diagnostics._harness import (
    PacedLoop,
    attach_console_logger,
    default_config_path,
    load_rig_config,
    resolve_device_or_exit,
)

# Safety limit: maximum allowed motor speed
MAX_SPEED = 0.25

DEFAULT_CONFIG = default_config_path(__file__, "configs", "apisqueen.yaml")

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_apisqueen",
    scope="flowgames.hw_diagnostics",
)


def run_sinusoidal_actuation(
    freq_hz: float,
    ampl: float,
    bias: float,
    actuator: ActuatorApisqueen,
) -> None:
    """Run sinusoidal actuation on the Apisqueen motors.

    Args:
        freq_hz: Frequency in Hz.
        ampl: Amplitude of sinusoid (normalized motor speed).
        bias: Bias offset (normalized motor speed).
        actuator: Initialized ActuatorApisqueen instance.

    Raises:
        ValueError: If parameters would cause speed to exceed MAX_SPEED limit.
    """
    # Validate that the maximum speed (bias + ampl) doesn't exceed limit
    max_possible_speed = bias + abs(ampl)
    min_possible_speed = bias - abs(ampl)

    if max_possible_speed > MAX_SPEED or min_possible_speed < -MAX_SPEED:
        raise ValueError(
            f"Speed would exceed safety limit of {MAX_SPEED}. "
            f"Max speed: {max_possible_speed:.3f}, Min speed: {min_possible_speed:.3f}. "
            f"Please choose bias and ampl values such that "
            f"|bias + ampl| <= {MAX_SPEED} and |bias - ampl| <= {MAX_SPEED}."
        )
    n_actuators = actuator.config.n_actuators

    success = False
    with gg.GracefulShutdown() as g:
        while not success and not g.stop:
            try:
                # Send zero command first (safe start)
                actuator.apply({i: 0.0 for i in range(n_actuators)})
                success = True
            except serial.SerialException as e:
                logger.error(f"Failed to send zero command: {e}")
                time.sleep(0.1)

        logger.info(
            f"Starting sinusoidal control | freq={freq_hz} Hz | ampl={ampl} | bias={bias}"
        )

        # PacedLoop uses perf_counter(): the highest-resolution monotonic
        # clock, meant for measuring short intervals. time()/monotonic() are
        # ~15 ms coarse on Windows, so two 30 Hz iterations could read the
        # same value -- a zero dt that crashed the real_freq division below.
        pace = PacedLoop(rate_hz=30.0)
        last_loop_time = None  # for measuring real frequency

        while not g.stop:
            if not pace.ready():
                continue

            loop_time = time.perf_counter()
            t = loop_time - pace.t0

            if last_loop_time is None:
                real_freq = 0.0
            else:
                real_freq = 1.0 / (loop_time - last_loop_time)
            last_loop_time = loop_time

            # Sinusoidal speed command with bias offset
            if freq_hz <= 0:
                speed = (
                    bias  # Constant command if frequency is zero or negative
                )
            else:
                speed = bias + ampl * np.sin(2 * np.pi * freq_hz * t)

            try:
                actuator.apply({i: speed for i in range(n_actuators)})
            except serial.SerialException as e:
                logger.error(f"SerialException during actuation: {e}")
                continue

            # A deliberate print: this 30 Hz console ticker would flood the
            # structured goggles sinks (see docs/standards/
            # code-organization.md, "Logging vs. print").
            print(
                f"t={t:6.2f}s | "
                f"cmd_freq={real_freq:5.1f} Hz | "
                f"target={speed:7.3f}"
            )


def main() -> None:
    """Parse arguments, build the actuator, and run the diagnostic."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--freq",
        type=float,
        required=True,
        help="Sinusoid frequency in Hz",
    )
    parser.add_argument(
        "--ampl",
        type=float,
        required=True,
        help="Sinusoid amplitude (normalized motor speed)",
    )
    parser.add_argument(
        "--bias",
        type=float,
        required=True,
        help="Bias offset (normalized motor speed)",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the Apisqueen config YAML (default: the copy next to "
        "this script, so any working directory works).",
    )
    parser.add_argument(
        "--detect-port",
        action="store_true",
        help="Auto-detect Apisqueen USB port (overrides config)",
    )

    args = parser.parse_args()

    attach_console_logger()
    config = load_rig_config(
        "apisqueen",
        path=args.config,
        require=() if args.detect_port else ("port",),
    )

    actuator = None
    try:
        if args.detect_port:
            config["port"] = resolve_device_or_exit(
                ActuatorApisqueen, "Apisqueen USB device"
            )
        actuator = get_actuator(get_actuator_config_from_dict(config))
        actuator = cast(ActuatorApisqueen, actuator)
        run_sinusoidal_actuation(args.freq, args.ampl, args.bias, actuator)
    except ValueError as e:
        logger.error(f"Invalid actuation value: {e}")
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        if actuator is not None:
            try:
                actuator.stop()
            except Exception as e:
                logger.error(
                    f"Failed to stop the Apisqueen motors ({e!r}) -- they "
                    "may still be spinning."
                )
        gg.finish()


if __name__ == "__main__":
    main()

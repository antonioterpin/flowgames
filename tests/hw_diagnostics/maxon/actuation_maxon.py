r"""Command line interface to test sinusoidal actuation of Maxon motors.

Commands the Maxon EPOS2 cylinder motor with sinusoidal or constant speed
profiles. Useful for verifying EPOS serial protocol communication and motor
feedback.
"""

import argparse
import time
from typing import cast

import goggles as gg
import numpy as np
from serial import SerialException

from flowgames.actuation import get_actuator, get_actuator_config_from_dict
from flowgames.actuation.hw import ActuatorMaxon
from tests.hw_diagnostics._harness import (
    PacedLoop,
    attach_console_logger,
    default_config_path,
    load_rig_config,
    resolve_device_or_exit,
)

DEFAULT_CONFIG = default_config_path(__file__, "..", "configs", "maxon.yaml")

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_maxon",
    scope="flowgames.hw_diagnostics",
)


def run_sinusoidal_actuation(
    freq_hz: float,
    ampl_rpm: float,
    config: dict,
) -> None:
    """Run sinusoidal actuation on the Maxon motor.

    Args:
        freq_hz: Frequency in Hz.
        ampl_rpm: Amplitude in RPM.
        config: Motor configuration.
    """
    motor = get_actuator(get_actuator_config_from_dict(config))
    motor = cast(ActuatorMaxon, motor)

    try:
        success = False
        with gg.GracefulShutdown() as g:
            while not success and not g.stop:
                try:
                    # Send zero command first (safe start)
                    motor.apply({motor.NodeID: 0.0})
                    success = True
                except SerialException as e:
                    motor.handle_hardware_error(e)

            logger.info(
                f"Starting sinusoidal control | freq={freq_hz} Hz | ampl={ampl_rpm} RPM"
            )

            # PacedLoop uses perf_counter(): the highest-resolution monotonic
            # clock, meant for measuring short intervals. time()/monotonic()
            # are ~15 ms coarse on Windows, so two 30 Hz iterations could
            # read the same value -- a zero dt that crashed the real_freq
            # division below.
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

                # Sinusoidal RPM
                if freq_hz <= 0:
                    rpm = ampl_rpm  # Constant command if frequency <= 0
                else:
                    rpm = ampl_rpm * np.sin(2 * np.pi * freq_hz * t)

                normalized_speed = rpm / float(motor.max_actuation_speed)

                try:
                    motor.apply({motor.NodeID: normalized_speed})
                except SerialException as e:
                    motor.handle_hardware_error(e)
                    continue

                feedback_rpm = motor.get_feedback()[0]

                # A deliberate print: this 30 Hz console ticker would flood
                # the structured goggles sinks (see docs/standards/
                # code-organization.md, "Logging vs. print").
                print(
                    f"t={t:6.2f}s | "
                    f"cmd_freq={real_freq:5.1f} Hz | "
                    f"target={rpm:7.2f} RPM | "
                    f"feedback={feedback_rpm:7.2f} RPM"
                )
    finally:
        # Always put the motor into a safe state on exit (including Ctrl-C).
        # close() issues a bounded, best-effort stop + disable, so unlike the
        # implicit __del__ path it cannot hang on a leaked synchronization lock
        # and leave the motor spinning at its last setpoint.
        motor.close()


def main() -> None:
    """Parse arguments, resolve the device, and run the diagnostic."""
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
        help="Sinusoid amplitude in RPM",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the Maxon config YAML (default: the copy next to "
        "this script's directory, so any working directory works).",
    )
    parser.add_argument(
        "--detect-port",
        action="store_true",
        help="Detect the port automatically",
    )

    args = parser.parse_args()

    attach_console_logger()
    config = load_rig_config(
        "maxon", path=args.config, require=("epos_library_path",)
    )

    try:
        if args.detect_port:
            config["port"] = resolve_device_or_exit(
                ActuatorMaxon, "Maxon USB device"
            )
        run_sinusoidal_actuation(args.freq, args.ampl, config)
    except ValueError as e:
        logger.error(f"Invalid actuation value: {e}")
    except KeyError as e:
        logger.error(
            f"""Invalid key: {e}.

This is most likely because the actuator installed does not
match the configuration file."""
        )
    except SerialException:
        logger.error(
            """Failed to establish serial connection.

This is most likely because the actuator is not properly connected
or the port in the configuration file is incorrect.
"""
        )
    finally:
        gg.finish()


if __name__ == "__main__":
    main()

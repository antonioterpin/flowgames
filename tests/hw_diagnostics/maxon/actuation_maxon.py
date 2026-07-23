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

logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_maxon_sinusoidal",
    scope="flowgames.hw_diagnostics.actuation_maxon_sinusoidal",
)

gg.attach(
    gg.ConsoleHandler(
        name="flowgames.console",
        level=gg.INFO,
    ),
    scopes=["flowgames"],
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

            # perf_counter(): the highest-resolution monotonic clock, meant
            # for measuring short intervals. time()/monotonic() are ~15 ms
            # coarse on Windows, so two 30 Hz iterations could read the same
            # value -- a zero dt that crashed the real_freq division below.
            t0 = time.perf_counter()
            period = 1.0 / 30.0  # 30 Hz
            next_command = t0

            last_loop_time = None  # for measuring real frequency

            while not g.stop:

                now = time.perf_counter()
                if now < next_command:
                    time.sleep(1e-5)  # Sleep a bit to avoid busy waiting
                    continue
                next_command += period

                loop_time = time.perf_counter()
                t = loop_time - t0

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


if __name__ == "__main__":
    config = gg.load_configuration("tests/hw_diagnostics/configs/maxon.yaml")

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
        "--detect-port",
        action="store_true",
        help="Detect the port automatically",
    )

    args = parser.parse_args()

    if args.detect_port:
        ports = ActuatorMaxon.detect_port()
        if not ports:
            logger.error("No Maxon USB device detected.")
            gg.finish()
            raise SystemExit(1)
        logger.info(f"Detected Maxon USB device on port: {ports[0]}")
        config["port"] = ports[0]

    try:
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

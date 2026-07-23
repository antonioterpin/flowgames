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

# Safety limit: maximum allowed motor speed
MAX_SPEED = 0.25


logger = gg.get_logger(
    "flowgames.hw_diagnostics.actuation_apisqueen_sinusoidal",
    scope="flowgames.hw_diagnostics.actuation_apisqueen_sinusoidal",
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

        # perf_counter(): the highest-resolution monotonic clock, meant for
        # measuring short intervals. time()/monotonic() are ~15 ms coarse on
        # Windows, so two 30 Hz iterations could read the same value -- a zero
        # dt that crashed the real_freq division below.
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

            print(
                f"t={t:6.2f}s | "
                f"cmd_freq={real_freq:5.1f} Hz | "
                f"target={speed:7.3f}"
            )


if __name__ == "__main__":
    config = gg.load_configuration(
        "tests/hw_diagnostics/configs/apisqueen.yaml"
    )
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
        "--detect-port",
        action="store_true",
        help="Auto-detect Apisqueen USB port (overrides config)",
    )

    args = parser.parse_args()

    actuator = None
    try:
        if args.detect_port:
            ports = ActuatorApisqueen.detect_port()
            if not ports:
                logger.error("No Apisqueen USB device detected.")
                gg.finish()
                raise SystemExit(1)
            config["port"] = ports[0]
            logger.info(f"Detected Apisqueen device on port: {config['port']}")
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
            except Exception:
                pass
        gg.finish()

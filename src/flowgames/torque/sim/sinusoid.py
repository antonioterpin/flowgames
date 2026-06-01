"""Implementation of the torque sensor interface in simulation."""

import time
from collections.abc import Callable

import numpy as np

from flowgames.torque.torque_sensor import TorqueSensor, TorqueSensorConfig


class TorqueSensorSim(TorqueSensor):
    """Simulation implementation of a torque sensor."""

    hw: bool = False

    def __init__(self, config: TorqueSensorConfig) -> None:
        """Initializes the simulated torque sensor.

        Args:
            config: The configuration for the torque sensor.
        """
        super().__init__(config)
        self._general_logger.info("Initialized simulated torque sensor.")

        sim_params = config.sim_config
        self.sin_freq_hz = float(
            sim_params.get("sin_freq_hz", 0.5)
        )  # disturbance frequency
        self.sin_amplitude = float(
            sim_params.get("sin_amplitude", 0.005)
        )  # disturbance amplitude

        # injected torque (set by TorquePublisher.on_torque)
        self.avg_torque: float = 0.0

        # data rate
        self.freq: float = 10  # Hz
        self.zero_time: float = time.perf_counter()
        self.last_time: float = self.zero_time

    @classmethod
    def detect_port(cls) -> list[str]:
        """Identify the port of the connected torque sensor.

        Returns:
            list[str]: A list of serial port device names where a connection
                to the torque sensor is successfully established.
                Returns an empty list if no connections are found.
        """
        # In simulation, we do not have actual ports
        return []

    def start(self) -> None:
        """Starts the sensor measurements."""
        self._general_logger.info(
            "Starting simulated torque sensor measurements."
        )

    def stop(self) -> None:
        """Stops the sensor measurements."""
        self._general_logger.info(
            "Stopping simulated torque sensor measurements."
        )

    def set_zero(self) -> None:
        """Sets the current measurement as the zero point."""
        self._general_logger.info(
            "Setting zero point for simulated torque sensor."
        )
        self.zero_time = time.perf_counter()
        self.last_time = self.zero_time

    def get_datarate(self) -> str:
        """Gets the current data rate of the sensor.

        Returns:
            The current data rate as a string (e.g., "10").
        """
        return str(self.freq)

    def set_datarate(self, datarate: int) -> None:
        """Set the data rate of the sensor.

        Args:
            datarate: The desired data rate in Hz.
        """
        if not isinstance(datarate, int) or datarate <= 0:
            raise ValueError("Invalid data rate")
        self.freq = datarate

    def read_measurement(self) -> float | None:
        """Reads a single measurement from the sensor.

        This is a blocking call that simulates the data rate.

        Returns:
            The measured value, or None if no valid measurement was read.
        """
        # Get the current time in seconds
        t = time.perf_counter()
        if t - self.last_time < 1 / self.freq:
            # Blocking call to simulate data rate
            time.sleep(1 / self.freq - (t - self.last_time))
        self.last_time = time.perf_counter()
        out = float(
            self.avg_torque
            + self.sin_amplitude
            * np.sin(
                2 * np.pi * self.sin_freq_hz * (self.last_time - self.zero_time)
            )
        )
        return out

    def on_torque_measurement(self, value: float) -> None:
        """Callback to set external torque value.

        Args:
            value: The external torque value to set.
        """
        self.avg_torque = float(value)

    def get_callbacks(self) -> dict[str, Callable]:
        """Get the callback functions for the torque sensor.

        Returns:
            dict[str, Callable]: A dictionary of callback functions.
        """
        return {"on_torque_measurement": self.on_torque_measurement}

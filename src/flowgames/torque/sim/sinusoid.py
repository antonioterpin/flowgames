"""Implementation of the torque sensor interface in simulation."""

import time
from collections.abc import Callable

import numpy as np

from flowgames import settings
from flowgames.sim_water_channel.rpc import ChannelStateClient
from flowgames.torque.torque_sensor import TorqueSensor, TorqueSensorConfig

# Sensor key the channel exposes for torque (semantic, fixed for this sensor).
_CHANNEL_TORQUE_KEY = "torque"


class TorqueSensorSim(TorqueSensor):
    """Simulation implementation of a torque sensor."""

    hw: bool = False

    def __init__(self, config: TorqueSensorConfig) -> None:
        """Initializes the simulated torque sensor.

        Args:
            config: The configuration for the torque sensor.
        """
        super().__init__(config)
        self._summary_logger.info("Initialized simulated torque sensor.")

        sim_params = config.sim_config
        self.sin_freq_hz = float(
            sim_params.get("sin_freq_hz", 0.5)
        )  # disturbance frequency
        self.sin_amplitude = float(
            sim_params.get("sin_amplitude", 0.005)
        )  # disturbance amplitude

        # injected torque (set by TorquePublisher.on_torque)
        self.avg_torque: float = 0.0

        # Pull-based coupling (sim-only): when settings.CHANNEL_RPC is set, each
        # read pulls torque from the water channel instead of from the canned
        # disturbance alone. Connected in start(); None means self-contained.
        self._channel_client: ChannelStateClient | None = None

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
        """Start measurements; connect to the channel if a run couples one.

        Raises:
            RuntimeError: If ``settings.CHANNEL_RPC`` is set but unreachable.
        """
        self._summary_logger.info(
            "Starting simulated torque sensor measurements."
        )
        if settings.CHANNEL_RPC is not None and self._channel_client is None:
            self._channel_client = ChannelStateClient(
                settings.CHANNEL_RPC, name=f"{self.config.name}_channel"
            )
            self._summary_logger.info(
                f"Torque sensor pulling '{_CHANNEL_TORQUE_KEY}' from water "
                f"channel at {settings.CHANNEL_RPC}."
            )

    def stop(self) -> None:
        """Stops the sensor measurements."""
        self._summary_logger.info(
            "Stopping simulated torque sensor measurements."
        )
        if self._channel_client is not None:
            self._channel_client.close()
            self._channel_client = None

    def set_zero(self) -> None:
        """Sets the current measurement as the zero point."""
        self._summary_logger.info(
            "Setting zero point for simulated torque sensor."
        )
        self.zero_time = time.perf_counter()
        self.last_time = self.zero_time

    def reset_episode(self) -> None:
        """Reset all simulation state that belongs to one episode."""
        if self._channel_client is not None:
            self._channel_client.reset_state()
        self.avg_torque = 0.0
        self.set_zero()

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
        # Pull the live torque from the water channel when coupled; a None
        # reading (channel not ready) leaves the last value in place.
        if self._channel_client is not None:
            value = self._channel_client.get_state().get(_CHANNEL_TORQUE_KEY)
            if value is not None:
                self.avg_torque = float(value)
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

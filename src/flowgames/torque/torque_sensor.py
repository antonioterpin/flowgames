"""Torque sensor interface."""

from abc import abstractmethod

import goggles as gg

from flowgames.component import Component
from flowgames.logging import get_loggers
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.torque.gsv3.config import TorqueSensorConfig


class TorqueSensor(Component):
    """Abstract class for a torque sensor."""

    config: TorqueSensorConfig
    hw: bool = RUN_ON_HARDWARE
    _summary_logger: gg.GogglesLogger
    _episodic_logger: gg.GogglesLogger

    def __init__(self, config: TorqueSensorConfig) -> None:
        """Initializes the torque sensor.

        Args:
            config: The configuration for the torque sensor.
        """
        self.set_loggers()
        self.config = config
        self._summary_logger.info(
            f"Initialization completed with params {config}."
        )

    @abstractmethod
    def start(self) -> None:
        """Starts the sensor measurements."""

    @abstractmethod
    def set_zero(self) -> None:
        """Sets the current measurement as the zero point."""

    @abstractmethod
    def get_datarate(self) -> str:
        """Gets the current data rate of the sensor.

        Returns:
            str: The current data rate as a string (e.g., "10").
        """

    @abstractmethod
    def set_datarate(self, datarate: int) -> None:
        """Set the data rate of the sensor.

        Args:
            datarate: The desired data rate in Hz.
        """

    @abstractmethod
    def read_measurement(self) -> float | None:
        """Reads a single measurement from the sensor.

        Returns:
            Optional[float]:
                The measured value, or None if no valid measurement was read.
        """

    @abstractmethod
    def stop(self) -> None:
        """Stops the sensor measurements."""

    def reset_episode(self) -> None:
        """Reset episode-dependent sensor state, if any."""

    @classmethod
    @abstractmethod
    def detect_port(cls) -> list[str]:
        """Identify the port of the connected torque sensor.

        Returns:
            list[str]: A list of serial port device names where a connection
                to the torque sensor is successfully established.
                Returns an empty list if no connections are found.
        """

    def set_loggers(self) -> None:
        """Set the summary and episodic loggers for the torque sensor."""
        summary_logger, episodic_logger = get_loggers()
        if summary_logger is None or episodic_logger is None:
            summary_logger = gg.get_logger(
                "flowgames.torque.sensor",
                scope="flowgames.torque.sensor",
                with_metrics=True,
            )
            episodic_logger = summary_logger
        self._summary_logger = summary_logger
        self._episodic_logger = episodic_logger

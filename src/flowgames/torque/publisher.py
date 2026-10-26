"""A TinyNode that publishes torque data from a torque sensor."""

import threading
import time

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import get_loggers
from flowgames.torque.factory import get_torque_sensor
from flowgames.torque.torque_sensor import TorqueSensorConfig

VALID_CMDS = [
    "set_zero",  # Set the current value as the zero point
    "reset_simulation",  # Reset episode-dependent simulation state
]


class TorquePublisher(ComponentNode):
    """A TinyNode that publishes torque data from a torque sensor."""

    _summary_logger: gg.GogglesLogger
    _episodic_logger: gg.GogglesLogger

    def __init__(
        self,
        torque_sensor_config: TorqueSensorConfig,
        network_config: TinyNetworkConfig,
    ) -> None:
        """Initializes the TorquePublisher node.

        Args:
            torque_sensor_config:
                The torque sensor configuration.
            network_config: The network configuration.
        """
        self.latest_torque: float | None = None
        self._running = False
        self._worker: threading.Thread | None = None
        self._first_measurement_event = threading.Event()
        self._lock = threading.Lock()  # thread-safe access to latest_torque
        self._acquisition_lock = threading.Lock()

        self.set_loggers()
        self.torque_sensor = get_torque_sensor(torque_sensor_config)
        self.torque_sensor.register_callbacks(self)
        self.config = torque_sensor_config
        self.is_stopping = False
        self.episode_number = self.config.first_episode_number
        self.timeout = torque_sensor_config.timeout

        # Initialize the TinyNode
        super().__init__(
            name=torque_sensor_config.name,
            network_config=network_config,
            info_topic=self.config.info_topic,
        )

        # Initialize the filter
        self.filter = gg.filters.create_concat_filter(
            torque_sensor_config.filter_configs
        )

    def get_torque(self) -> float:
        """Get the latest filtered torque measurement.

        Returns:
            The latest filtered torque measurement.
        """
        with self._lock:
            assert (
                self.latest_torque is not None
            ), "get_torque called before any torque was measured."
            return self.latest_torque

    def stop(self) -> None:
        """Stop the TorquePublisher node and the torque sensor."""
        if self.is_stopping:
            return
        self._summary_logger.info(f"Stopping torque sensor node {self.name}...")
        self.is_stopping = True

        self._running = False
        if self._worker:
            self._worker.join(timeout=1.0)
        try:
            self.torque_sensor.stop()
            self._summary_logger.info(
                f"Torque sensor stopped successfully. Name: {self.name}"
            )
        except Exception as e:
            self._summary_logger.error(f"Failed to stop torque sensor: {e}")

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        """Handle torque-publisher specific commands."""
        self._summary_logger.debug(
            f"Node '{self.name}' received command: {cmd.command}"
        )

        if cmd.command == "set_zero":
            self.torque_sensor.set_zero()
            self.ready()
            return

        if cmd.command == "reset_simulation":
            if self.torque_sensor.hw:
                raise ValueError(
                    "reset_simulation is only"
                    " valid for simulated torque sensors."
                )

            with self._acquisition_lock:
                with self._lock:
                    self.torque_sensor.reset_episode()
                    self.filter.reset()

                    last_valid_time = time.perf_counter()
                    meas = self.read_once()

                    while meas is None:
                        now = time.perf_counter()
                        if now - last_valid_time > self.config.timeout:
                            raise TimeoutError(
                                "No valid torque measurement received after "
                                f"simulation reset. node='{self.name}'"
                            )
                        meas = self.read_once()

                    self.latest_torque = self.filter(np.array([meas])).item()

            self._first_measurement_event.set()
            self.ready()
            return

        raise ValueError(
            f"Received invalid command: {cmd.command}. "
            f"Valid commands are: {BASE_VALID_CMDS + VALID_CMDS}"
        )

    def read_once(self) -> float | None:
        """Read a single torque measurement from the sensor.

        Returns:
            The torque measurement, or None if reading failed.
        """
        try:
            measurement = self.torque_sensor.read_measurement()
            if measurement is None:
                return None
            return float(measurement)
        except Exception as e:
            self._episodic_logger.warning(
                f"Failed to read torque measurement: {e}"
            )
            return None

    def startup(self, measure_hz: float) -> None:
        """Configure and start the torque sensor.

        Args:
            measure_hz: The measurement rate in Hz (> 0).
        """
        self._summary_logger.info(
            f"Starting torque sensor with measurement rate {measure_hz} Hz."
        )
        self.torque_sensor.set_datarate(int(measure_hz))
        if self.config.zero_on_startup:
            self.torque_sensor.set_zero()
        self.torque_sensor.start()

        self._running = True
        self._worker = threading.Thread(
            target=self._read_loop,
            daemon=True,
        )
        self._worker.start()

    def _read_loop(self) -> None:
        """Internal loop to read measurements at the specified rate."""
        last_valid_time = time.perf_counter()

        while self._running:
            with self._acquisition_lock:
                meas = self.read_once()
                now = time.perf_counter()
                if meas is not None:
                    with self._lock:
                        self.latest_torque = self.filter(
                            np.array([meas])
                        ).item()
                    self._first_measurement_event.set()
                    last_valid_time = now
            if now - last_valid_time > self.config.timeout:
                self._summary_logger.error(
                    f"No valid torque measurement received in the last "
                    f"{self.config.timeout} seconds. node='{self.name}'"
                )
                last_valid_time = now

    def wait_for_first_measurement(self, timeout: float | None = None) -> bool:
        """Wait for the first torque measurement to arrive.

        Args:
            timeout: Maximum time to wait in seconds. None means wait
                indefinitely.

        Returns:
            True if the first measurement arrived, False if timeout occurred.
        """
        return self._first_measurement_event.wait(timeout=timeout)

    def set_loggers(self) -> None:
        """Set the loggers for the TorquePublisher and its torque sensor."""
        summary_logger, episodic_logger = get_loggers()
        if summary_logger is None or episodic_logger is None:
            summary_logger = gg.get_logger(
                "flowgames.torque.publisher",
                scope="flowgames.torque.publisher",
                with_metrics=True,
            )
            episodic_logger = summary_logger
        self._summary_logger = summary_logger
        self._episodic_logger = episodic_logger

        # Also refresh loggers on the internal torque sensor if it exists.
        if hasattr(self, "torque_sensor"):
            self.torque_sensor.set_loggers()

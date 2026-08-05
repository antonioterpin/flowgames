"""Implementation of the Actuator interface on Apisqueen motors."""

import json
import time

import goggles as gg
import numpy as np
import serial

from flowgames.actuation.actuator import ActuationCommand, Actuator
from flowgames.usb import find_devices
from flowgames.utils import (
    synchronized,
)

from .config import ActuatorConfigApisqueen

# USB identity of the Apisqueen controller (STM32 ST-Link virtual COM port).
_APISQUEEN_VID = 0x0483
_APISQUEEN_PID = 0x374B

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


class ActuatorApisqueen(Actuator):
    """Hardware actuator implementation for Apisqueen motors."""

    serial_connection: serial.Serial | None = None
    hw: bool = True

    def __init__(self, config: ActuatorConfigApisqueen) -> None:
        """Initializes the hardware actuator.

        Args:
            config: The configuration for the actuator.
        """
        super().__init__(config)
        self.config = config
        if self.mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode '{self.mode}' for Apisqueen"
                " actuator. Only 'speed' mode is supported."
            )
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorApisqueen __init__"

        self.max_actuation_speed = config.max_actuation_speed
        self._command_state = np.zeros(config.n_actuators)

        summary_logger.info(
            "Connecting to Apisqueen hardware actuator for node:"
            f" {self.config.name}"
        )
        self.serial_connection = self._connect()
        summary_logger.info("Hardware actuator connection established.")

    def _connect(self) -> serial.Serial:
        """Connects to the actuator controller via serial.

        Returns:
            serial.Serial: The serial connection.

        Raises:
            serial.SerialException: If the connection fails.
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorApisqueen _connect"
        summary_logger.debug("Establishing hardware actuator connection.")
        # Open the serial connection
        try:
            serial_connection = serial.Serial(
                self.config.port,
                self.config.baud_rate,
                timeout=1,
            )
        except serial.SerialException as e:
            summary_logger.error(f"Failed to connect to actuator: {e}")
            raise e
        summary_logger.debug("Hardware serial connection established.")

        if serial_connection and serial_connection.is_open:
            # Clear the buffers
            serial_connection.readline()
            serial_connection.flush()
        return serial_connection

    @synchronized
    def _get_feedback(self) -> np.ndarray:
        """Get the current feedback from the actuators (speed).

        Returns:
            np.ndarray: The speeds of the actuators.

        Raises:
            ConnectionError: If the serial connection is not open.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorApisqueen _get_feedback"
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")

        try:
            self.serial_connection.write(
                json.dumps(
                    {
                        "command": "get",
                    }
                )
                .replace(" ", "")
                .encode()
            )
            self.serial_connection.flush()
            response = self.serial_connection.readline().decode().strip()
            episodic_logger.debug(
                f"Received actuation feedback response: {response}"
            )
            if "rpm" in response:
                self._feedback = np.array(json.loads(response)["rpm"])
            else:
                episodic_logger.warning(
                    f"rpm not in feedback response: {response}, node"
                    f" '{self.config.name}'"
                )
        except json.JSONDecodeError as e:
            episodic_logger.error(
                f"Bad actuation feedback response: {e}, node"
                f" '{self.config.name}'"
            )
            raise e
        return self._feedback

    @synchronized
    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Apply the actuation command to the actuators.

        Args:
            command: Positional index (0-based) -> normalized speed in [-1, 1].
                Missing indices default to 0.0.
            wait: Whether to wait for the actuator to reach the commanded state
            before returning.

        Raises:
            ConnectionError: If the serial connection is not open.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorApisqueen _apply_command"
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")

        command_arr = np.array(
            [
                command.get(i, self._command_state[i])
                for i in range(self.config.n_actuators)
            ]
        )

        # Scale command from [-1, 1] to actual speed range
        command_scaled = (
            np.clip(command_arr, -1.0, 1.0) * self.max_actuation_speed
        )

        # Send the actuation values
        cmd = json.dumps(
            {
                "command": "set",
                "pwm": command_scaled.tolist(),
            }
        ).encode()
        self.serial_connection.write(cmd)

        self.serial_connection.flush()

        response = self.serial_connection.readline().decode().strip()
        if "status" not in response:
            episodic_logger.error(
                f"Unexpected response from the serial port: {response}, node"
                f" '{self.config.name}'"
            )
            raise Exception("Unexpected response from the serial port.")

        try:
            response = json.loads(response)
        except Exception as e:
            episodic_logger.error(
                f"Failed to parse response: {response}. Error: {e}, node"
                f" '{self.config.name}'"
            )
            raise e

        if response["status"] == "success":
            self._command_state = command_arr
            episodic_logger.debug(
                f"Actuation set to {command}, node '{self.config.name}'"
            )
        else:
            episodic_logger.error(
                f"Failed to set actuation: {response}, node"
                f" '{self.config.name}'"
            )
            raise Exception("Failed to set actuation.")

        if wait:
            # NOTE: At the moment, Apisqueen motors are not properly returning
            # their current speed in the feedback.
            # We simply wait for the command to take effect before returning
            time.sleep(0.5)

        return {}

    def set_mode(self, mode: str) -> None:
        """Set the actuation mode.

        Note: Apisqueen actuators only support "speed" mode, so this method will
        raise an error if any other mode is set.

        Args:
            mode: The actuation mode to set (e.g. "speed", "current", or
            "position").

        Raises:
            ValueError: If an unsupported mode is set.
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorApisqueen set_mode"
        if mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for Apisqueen actuator. "
                "Only 'speed' mode is supported."
            )
        summary_logger.info(f"Setting Apisqueen actuator mode to: {mode}")

    @synchronized
    def stop(self) -> None:
        """Stop actuators.

        Raises:
            ConnectionError: If the serial connection is not open.
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorApisqueen stop"
        summary_logger.info("Stopping Apisqueen actuator...")
        if self.serial_connection is None or not self.serial_connection.is_open:
            raise ConnectionError("Serial connection is not open.")
        self.apply({i: 0.0 for i in range(self.config.n_actuators)})

    def _set_loggers(self) -> None:
        """Set up the summary and episodic loggers for the actuator."""
        global summary_logger, episodic_logger
        summary_logger, episodic_logger = self.get_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorApisqueen _set_loggers"
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorApisqueen _set_loggers"

    @classmethod
    def detect_port(cls) -> list[str]:
        """Detect the serial port of each Apisqueen controller.

        Matches the controller's USB identity (the STM32 ST-Link virtual COM
        port) rather than a description substring, and returns one port per
        physical controller. Has no side effects -- it never opens a port.

        Returns:
            One device path per detected controller. Empty if none are found.
        """
        devices = find_devices(vid=_APISQUEEN_VID, pid=_APISQUEEN_PID)
        return [device.device for device in devices]

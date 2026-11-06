"""Implementation of the torque sensor interface on hardware."""

from typing import ClassVar

import serial

from flowgames.torque.torque_sensor import TorqueSensor, TorqueSensorConfig
from flowgames.usb import (
    UsbSerialPort,
    find_devices,
    group_by_device,
    list_usb_serial_ports,
)

# USB identity of the GSV-3USB amplifier (FTDI FT2232). Each amplifier exposes
# two serial interfaces; the GSV measurement stream is on interface 0.
_GSV_VID = 0x0403
_GSV_PID = 0x6010
_GSV_DESCRIPTION = "GSV"


class TorqueSensorGSV(TorqueSensor):
    """Hardware implementation of a torque sensor."""

    hw: bool = True

    DATARATES: ClassVar[dict[str, bytes]] = {
        "1": b"\x08\xb3\xb4",
        "10": b"\x08\xf8\x5f",
        "50": b"\x07\xfc\xf3",
        "100": b"\x06\xfc\xf3",
        "500": b"\x04\xfd\x8f",
        "1000": b"\x03\xfd\x8f",
    }

    def __init__(self, config: TorqueSensorConfig) -> None:
        """Initializes the hardware torque sensor.

        Args:
            config: The configuration for the torque sensor.
        """
        super().__init__(config)
        self.serial_connection = self._connect()
        self._summary_logger.info("Initialized hardware torque sensor.")

    def start(self) -> None:
        """Starts the sensor measurements.

        Raises:
            ConnectionError: If the serial connection is not open.
        """
        self._summary_logger.info(
            "Starting hardware torque sensor measurements."
        )
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")
        self.serial_connection.write(b"\x24")
        self.serial_connection.flush()

    def _connect(self) -> serial.Serial:
        """Connects to the torque sensor via serial.

        Returns:
            Serial: The serial connection.
        """
        self._summary_logger.debug(
            "Establishing hardware torque sensor connection."
        )
        # Open the serial connection
        try:
            serial_connection = serial.Serial(
                self.config.port,
                self.config.baud_rate,
                timeout=self.config.timeout,
            )
        except serial.SerialException as e:
            self._summary_logger.error(
                f"Failed to connect to torque sensor: {e}"
            )
            raise e
        self._summary_logger.debug("Hardware serial connection established.")

        if serial_connection and serial_connection.is_open:
            # Clear the buffers
            serial_connection.flush()
        return serial_connection

    def stop(self) -> None:
        """Stops the sensor measurements.

        Raises:
            ConnectionError: If the serial connection is not open.
        """
        self._summary_logger.info(
            "Stopping hardware torque sensor measurements."
        )
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")

        self.serial_connection.write(b"\x23")
        self.serial_connection.flush()
        # no response is provided,
        # but guarantees that no measurement is left in the buffer
        self.serial_connection.readline()

    def close(self) -> None:
        """Closes the serial connection to the sensor."""
        self._summary_logger.info("Closing hardware torque sensor connection.")
        if self.serial_connection and self.serial_connection.is_open:
            self.serial_connection.close()

    def set_zero(self) -> None:
        """Sets the current measurement as the zero point.

        Raises:
            ConnectionError: If the serial connection is not open.
        """
        self._summary_logger.info(
            "Setting zero point for hardware torque sensor."
        )
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")

        self.serial_connection.write(b"\x0c")
        self.serial_connection.flush()

    def get_datarate(self) -> str:
        """Get the current data rate of the sensor.

        Returns:
            The current data rate as a string (e.g., "10").

        Raises:
            ConnectionError: If the serial connection is not open.
            ValueError: If the reported data rate is not recognized.
        """
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")

        self.stop()
        self.serial_connection.write(b"\x8b")
        self.serial_connection.flush()
        data = self.serial_connection.readline()
        matching_rates = [k for k, v in self.DATARATES.items() if v in data]
        if not matching_rates:
            self._summary_logger.error(
                f"Invalid data rate: {data}."
                f" Valid rates are: {self.DATARATES.items()}"
            )
            raise ValueError("Invalid data rate")
        return matching_rates[0]

    def set_datarate(self, datarate: int) -> None:
        """Set the data rate of the sensor.

        Args:
            datarate: The desired data rate in Hz
                (1, 10, 50, 100, 500, or 1000).

        Raises:
            ValueError: If the data rate is invalid.
            ConnectionError: If the serial connection is not open.
        """
        self._summary_logger.info(
            f"Setting data rate to {datarate} Hz for hardware torque sensor."
        )
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")
        self.stop()
        key = f"{datarate}"
        if key not in self.DATARATES:
            raise ValueError("Invalid data rate")
        value = self.DATARATES[key]
        frame = b"\x8a" + value
        self.serial_connection.write(frame)
        self.serial_connection.flush()
        # no read needed (no response is provided)

    def read_measurement(self) -> float | None:
        """Reads a single measurement from the sensor.

        Returns:
            The measured value, or None if no valid measurement was read.

        Raises:
            ConnectionError: If the serial connection is not open.
        """
        if self.serial_connection is None:
            raise ConnectionError("Serial connection is not open.")
        prefix = self.serial_connection.read(1)
        if prefix == b"\xa5":
            meas_val = self.serial_connection.read(2)
            value = self._convert_meas_frame_to_meas_value(meas_val)

            # Remove outliers outside of the expected range for the sensor
            if abs(value) > 0.15:
                return None

            return value
        return None

    @staticmethod
    def _convert_meas_frame_to_meas_value(meas_frame: bytes) -> float:
        """Converts a measurement frame to a measurement value.

        Args:
            meas_frame: The raw measurement frame from the sensor.

        Returns:
            The converted measurement value.
        """
        return ((meas_frame[0] * 256 + meas_frame[1]) - 32768) / 32768

    @classmethod
    def list_amplifiers(cls) -> list[UsbSerialPort]:
        """List every connected GSV-3USB amplifier: serial number + data port.

        Matches the amplifier's USB identity and returns one entry per
        physical amplifier (deduplicated by USB serial number): interface 0,
        which carries the measurement stream. This has no side effects -- it
        never opens a port -- so it cannot disturb a sensor that is in use.
        The serial number is what ``local.yaml`` pins each sensor by, since
        ``/dev/ttyUSB*`` numbering is not stable across replug.

        Returns:
            The data-interface port of each physical amplifier, with its
            identifying metadata. Empty if none are connected.
        """
        return find_devices(
            vid=_GSV_VID,
            pid=_GSV_PID,
            description_contains=_GSV_DESCRIPTION,
        )

    @classmethod
    def detect_port(cls) -> list[str]:
        """Detect the data port of each connected GSV-3USB amplifier.

        The ports-only view of :meth:`list_amplifiers` (same enumeration,
        same no-side-effects guarantee).

        Returns:
            One data-interface device path per physical amplifier, e.g.
            ``["/dev/ttyUSB0", "/dev/ttyUSB4"]``. Empty if none are connected.
        """
        return [device.device for device in cls.list_amplifiers()]

    @classmethod
    def data_port_for_serial(cls, serial: str) -> str:
        """Return the data port of the amplifier with this USB serial number.

        Pins one specific amplifier by serial number, which -- unlike the
        ``/dev/ttyUSB*`` index -- is stable across replug. Use this when more
        than one amplifier is connected and which sensor is which must be
        deterministic. Has no side effects (never opens a port).

        Args:
            serial: USB serial number of the target amplifier.

        Returns:
            The interface-0 (measurement-stream) device path of the matching
            amplifier.

        Raises:
            RuntimeError: If no connected amplifier has that serial number.
        """
        groups = group_by_device(
            list_usb_serial_ports(
                vid=_GSV_VID,
                pid=_GSV_PID,
                description_contains=_GSV_DESCRIPTION,
            )
        )
        target = str(serial)
        if target not in groups:
            available = ", ".join(groups) or "none connected"
            raise RuntimeError(
                f"No GSV amplifier with USB serial '{target}' found "
                f"(connected: {available})."
            )
        return groups[target][0].device

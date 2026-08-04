"""Module to control the laser using serial communication."""

from __future__ import annotations

from enum import Enum

import goggles as gg
import serial
import serial.tools.list_ports

from flowgames.logging import (
    get_loggers,
)
from flowgames.vision.utils import is_int

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


class LaserStatus(Enum):
    """Enum class to define the status of the laser."""

    ENABLE = "enable"
    DISABLE = "disable"


class Laser:
    """Laser class to control the laser using serial communication."""

    CAM: int = 0
    ENER: int = 0  # Energy (reserved, default is 0).
    F1EXP: int = 0  # F1 exposure value
    EXTDLY: int = 0  # External delay in µs.
    EXTSKP: int = 0  # External skip.
    MANUFACTURER_NAME: str = "Silicon Labs"

    ser: serial.Serial | None = None

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        name: str = "LDPS_ETH1",
        baud_rate: int = 9600,
    ):
        """Initializes the laser object.

        Args:
            port: Port of the laser for serial communication.
            name: Name or identifier of the laser.
            baud_rate: Baud rate for the serial communication.
        """
        self.set_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in Laser __init__"
        self.port = port
        self.name = name

        if baud_rate not in [9600]:
            raise ValueError("baud_rate must be 9600")

        self.baud_rate = baud_rate

        # Open the serial connection
        self.ser = serial.Serial(
            port=port,
            baudrate=self.baud_rate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            # The controller's reply lands ~1 s after the command, so a 1 s
            # read timeout races it; 2 s leaves comfortable margin.
            timeout=2,
        )

        summary_logger.info(
            f"""Laser initialized with parameters:
            Port: {self.port}
            Name: {self.name}
            Baud rate: {self.baud_rate}"""
        )

    def send_command(
        self,
        freq: int = 50,
        ener_percent: int = 100,
        interf: int = 1000,
        status: LaserStatus = LaserStatus.ENABLE,
    ) -> None:
        """Sends the command to the laser.

        Args:
            freq: Frequency of the image capture.
            ener_percent: Energy percentage of the laser.
            interf: Inter-frame distance (pulse distance) in µs.
            status: Status of the laser.
        """
        if freq <= 0:
            raise ValueError("freq must be positive.")
        if not is_int(ener_percent):
            raise ValueError("ener_percent must be an integer.")
        if ener_percent <= 0 or ener_percent > 100:
            raise ValueError("ener_percent must be in (0, 100].")
        if not is_int(interf):
            raise ValueError(f"interf must be an integer, got {interf}.")
        if interf <= 0:
            raise ValueError("interf must be greater than 0.")

        # The frame time is twice the camera period as the
        # the cycle repeats every 2 frames.
        frame_time = 1 / freq * 1_000_000 * 2  # in us
        laser_period = interf * ener_percent / 100
        if laser_period > (0.5 * frame_time / 2):
            raise ValueError("Laser duty cycle is limited to 50%.")

        command = (
            f"TALKINGTO:{self.name};"
            + f"FREQ:{freq};"
            + f"CAM:{self.CAM};"
            + f"ENER:{self.ENER};"
            + f"ener%:{ener_percent};"
            + f"F1EXP:{self.F1EXP};"
            + f"INTERF:{interf};"
            + f"EXTDLY:{self.EXTDLY};"
            + f"EXTSKP:{self.EXTSKP};"
            + f"LASER:{status.value};"
        )
        if self.ser is None:
            raise serial.SerialException(
                "Serial connection is not established."
            )
        self.ser.write(f"{command}\r\n".encode("ascii"))
        self.ser.flush()
        response = self.ser.readline().decode("ascii")
        if response.strip() == "":
            raise serial.SerialException("No response from the laser.")

    @classmethod
    def from_config(cls, config) -> Laser:
        """Initialize the laser from a config file.

        Args:
            config: The laser configuration.

        Returns:
            An instance of Laser.
        """
        return Laser(
            port=config["laser_port"],
            name=config.get("laser_name", "LDPS_ETH1"),
            baud_rate=config.get("laser_baud_rate", 9600),
        )

    def disable_laser(self) -> None:
        """Disables the laser."""
        self.send_command(status=LaserStatus.DISABLE)

    def close(self) -> None:
        """Closes the serial connection."""
        if self.ser and self.ser.is_open:
            self.disable_laser()
            self.ser.close()

    @classmethod
    def detect_port(cls) -> list[str]:
        """Detects the available serial ports.

        Returns:
            List[str]: List of available serial ports.
        """
        ports = serial.tools.list_ports.comports()
        ports = [
            p
            for p in ports
            if "USB" in p.name and p.manufacturer == cls.MANUFACTURER_NAME
        ]

        example_config = {
            "laser_port": "/dev/ttyUSB0",
            "laser_name": "LDPS_ETH1",
            "laser_baud_rate": 9600,
            "laser_freq": 60,
            "laser_ener_percent": 100,
            "laser_interf": 2500,
        }

        # Try all usb ports by sending a command and waiting for a timeout
        for port in ports:
            device = f"/dev/{port.name}"
            example_config["laser_port"] = device
            found = False
            try:
                laser = Laser.from_config(example_config)
                # Probe with DISABLE: we only need a reply to identify the
                # port, so detection must never fire the beam.
                laser.send_command(
                    freq=example_config["laser_freq"],
                    ener_percent=example_config["laser_ener_percent"],
                    interf=example_config["laser_interf"],
                    status=LaserStatus.DISABLE,
                )
                laser.close()
                found = True
            except serial.SerialException:
                found = False
            if found:
                return [device]
        return []

    def __del__(self):
        """Destructor to close the serial connection.

        Uses the builtin ``Exception`` (not ``serial.SerialException``)
        because module globals such as ``serial`` may already be torn down
        to ``None`` during interpreter shutdown, which would otherwise raise
        "catching classes that do not inherit from BaseException".
        """
        try:
            self.close()
        except Exception:
            pass

    def set_loggers(
        self,
    ) -> None:
        """Set the loggers for the laser."""
        global summary_logger, episodic_logger  # noqa: PLW0603
        _summary_logger, _episodic_logger = get_loggers()
        if _summary_logger is not None and _episodic_logger is not None:
            summary_logger = _summary_logger
            episodic_logger = _episodic_logger
        else:
            summary_logger = gg.get_logger(
                "flowgames.vision.hw.laser",
                scope="flowgames.vision.hw.laser",
                with_metrics=True,
            )
            episodic_logger = summary_logger

    def get_loggers(
        self,
    ) -> tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
        """Get the loggers for the laser.

        Returns:
            tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
                The summary and episodic loggers.
        """
        return summary_logger, episodic_logger

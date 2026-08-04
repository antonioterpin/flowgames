"""Implementation of Maxon motor control using the Epos2 controller."""

import os
import re
import time
from ctypes import (
    CDLL,
    byref,
    c_int,
    c_int32,
    c_uint,
    c_ushort,
    cdll,
    create_string_buffer,
)

import goggles as gg
import numpy as np
import serial

from flowgames.actuation.actuator import ActuationCommand, Actuator
from flowgames.utils import POLLING_TIME_S, synchronized, timeout

from .config import ActuatorConfigMaxon

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None

# EPOS addresses FTDI devices over D2XX, so the controller has no
# /dev/tty* node and is reachable only through this interface.
_EPOS_INTERFACE_NAME = "USB"


def _enumerate_epos_ports(
    epos: CDLL,
    *,
    device_name: str,
    protocol_stack_name: str,
    interface_name: str,
    error_code: c_uint,
) -> list[str]:
    """List the EPOS port names the library exposes for a device.

    Args:
        epos: Loaded EPOS command library.
        device_name: EPOS device name, e.g. ``"EPOS2"``.
        protocol_stack_name: EPOS protocol stack name.
        interface_name: EPOS interface name, e.g. ``"USB"``.
        error_code: Buffer the library writes its error code into.

    Returns:
        The port names in library order, e.g. ``["USB0"]``.
    """
    names: list[str] = []
    buf = create_string_buffer(256)
    end_of_selection = c_int(0)
    start_of_selection = c_int(1)  # TRUE on the first call, FALSE after
    while True:
        ret = epos.VCS_GetPortNameSelection(
            device_name.encode("utf-8"),
            protocol_stack_name.encode("utf-8"),
            interface_name.encode("utf-8"),
            start_of_selection,
            buf,
            c_ushort(len(buf)),
            byref(end_of_selection),
            byref(error_code),
        )
        if ret == 0:
            break
        names.append(buf.value.decode("utf-8"))
        if end_of_selection.value:
            break
        start_of_selection = c_int(0)
    return names


class ActuatorMaxon(Actuator):
    """Class to control Maxon motors using the Epos2 controller."""

    hw: bool = True
    # Longest a position read may take for its sample to still be trusted;
    # 5 ms is an empirically chosen threshold.
    MAX_POSITION_READ_DELAY_S: float = 0.005

    def __init__(
        self,
        config: ActuatorConfigMaxon,
    ):
        """Initializes the Maxon class.

        Args:
            config: Configuration for the Maxon motor.
        """
        super().__init__(config)

        # Validate configuration
        if self.mode not in ["speed", "position", "current"]:
            raise ValueError(
                f"Unsupported actuation mode '{self.mode}' for Maxon actuator. "
                "Supported modes are 'speed', 'position', and 'current'."
            )
        if not (
            0 <= config.position_min <= 1 and 0 <= config.position_max <= 1
        ):
            raise ValueError(
                "position_min and position_max must be in the range [0, 1] for"
                " Maxon motor."
            )

        # Set up loggers
        global summary_logger, episodic_logger
        summary_logger, episodic_logger = self.get_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorMaxon __init__"
        summary_logger.info("Initializing Maxon motor...")

        # Store configuration parameters
        self.max_actuation_speed = config.max_actuation_speed
        self.max_actuation_current = config.max_actuation_current
        self.position_min = config.position_min
        self.position_max = config.position_max
        self.NodeID = config.node_id
        self.keyhandle = None
        self.device_name = config.device_name
        self.protocol_stack_name = config.protocol_stack_name
        self.timeout = config.timeout
        self.wait_timeout_s = config.wait_timeout_s
        self.use_real_position_mode = config.use_real_position_mode

        # return variable from library functions
        self.error_code = c_uint(0)
        self.device_error_code = c_uint(0)
        self.velocity = c_int(0)
        self.position = c_int(0)
        self.current = c_int32(0)

        # Load EPOS2 library
        self.epos_library_path = config.epos_library_path
        summary_logger.info(
            f"Loading EPOS2 library from {self.epos_library_path}"
        )
        if not os.path.exists(self.epos_library_path):
            raise FileNotFoundError(
                f"EPOS2 library not found at {self.epos_library_path}."
            )
        cdll.LoadLibrary(self.epos_library_path)
        self.epos = CDLL(self.epos_library_path)
        summary_logger.debug("EPOS2 library loaded successfully.")

        # The EPOS interface name (e.g. "USB") and a *hint* at the port name.
        # NOTE: the port index here is only a hint -- the EPOS D2XX port index
        # ("USB0") is independent of the kernel's /dev/ttyUSBN number, so the
        # real port name is resolved from the library in setup() via
        # _select_epos_ports(); see that method for the rationale.
        m = re.search(r"/dev/tty([A-Za-z]+)(\d+)$", config.port)
        if m:
            self.interface_name = m.group(1)
            self.interface_id = (  # e.g. "USB0" (hint)
                f"{m.group(1)}{m.group(2)}"
            )
        else:
            # config.port is already an EPOS port name (e.g. "USB0"), not a tty.
            self.interface_name = "USB"
            self.interface_id = config.port

        # --- Minimal velocity filter settings ---
        self._last_good_velocity = 0
        self._vel_outlier_factor = (
            2.0  # treat |v| > 2 * max_actuation_speed as implausible
        )

        # Setup the device
        self.setup()
        self.counts_per_rev = config.counts_per_rev

    def handle_maxon_returns(
        self, ret: int, error_code: c_uint, error_msg: str, success_message: str
    ) -> None:
        """Handle the return values from the Maxon motor.

        Args:
            ret:
                The return value from the library function.
            error_code:
                The error code from the library function.
            error_msg:
                The error message to log in case of failure.
            success_message:
                The success message to log in case of success.
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in handle_maxon_returns"
        if ret == 0:
            summary_logger.error(error_msg)
            summary_logger.error(f"Error Code: 0x{int(error_code.value):08x}")
            raise serial.SerialException()
        else:
            summary_logger.debug(success_message)

    @synchronized
    def setup(self) -> None:
        """Set up the Maxon device: put it in the right mode and enable it."""
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorMaxon setup"

        # Resolve the real EPOS port name from the library. The D2XX port index
        # ("USB0") is independent of the kernel's /dev/ttyUSBN number, so the
        # tty-derived hint is only used if the library actually reports it.
        epos_ports = self._select_epos_ports()
        if not epos_ports:
            raise serial.SerialException(
                "No EPOS2 device found via VCS_GetPortNameSelection "
                f"(error 0x{int(self.error_code.value):08x}). Is the motor "
                "connected and powered?"
            )
        if self.interface_id not in epos_ports:
            if len(epos_ports) > 1:
                summary_logger.warning(
                    f"Multiple EPOS ports {epos_ports}; '{self.interface_id}' "
                    f"is not among them -- using '{epos_ports[0]}'."
                )
            else:
                summary_logger.info(
                    f"Using EPOS port '{epos_ports[0]}' (hint "
                    f"'{self.interface_id}' not reported by the library)."
                )
            self.interface_id = epos_ports[0]

        # Open the device
        self.keyhandle = self.epos.VCS_OpenDevice(
            self.device_name.encode("utf-8"),
            self.protocol_stack_name.encode("utf-8"),
            self.interface_name.encode("utf-8"),
            self.interface_id.encode("utf-8"),
            byref(self.error_code),
        )
        if not self.keyhandle:
            summary_logger.error("Failed to open the device.")
            summary_logger.error(f"Error Code: {self.error_code.value}")
            raise serial.SerialException(
                "Failed to open the device. Error Code:"
                f" {self.error_code.value}"
            )
        summary_logger.debug("Device opened successfully.")

        # Clear any existing faults before starting normal operation.
        self.clear_faults()

        # Read and log any existing device errors before proceeding with setup.
        ret = self.epos.VCS_GetDeviceErrorCode(
            self.keyhandle,
            self.NodeID,
            c_ushort(1),
            byref(self.device_error_code),
            byref(self.error_code),
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.device_error_code,
            error_msg="Error getting device error code.",
            success_message=(
                f"Device error code: {self.device_error_code.value}."
            ),
        )

        # Set the actuation mode and enable the device
        self.set_mode(self.mode)
        self.set_enable_state()

        summary_logger.info("Device setup completed successfully.")

    @synchronized
    def clear_faults(self) -> None:
        """Clear any fault on the device and return it to 'disabled' state."""
        ret = self.epos.VCS_ClearFault(
            self.keyhandle, self.NodeID, byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Error clearing fault.",
            success_message="Fault cleared successfully.",
        )

    def set_mode(self, mode: str) -> None:
        """Set the actuation mode of the motor.

        Args:
            mode: The actuation mode to set (e.g., "velocity", "current",
            "position").
        """
        if mode == "speed":
            self.activate_velocity_mode()
        elif mode == "current":
            self.activate_current_mode()
        elif mode == "position":
            if self.use_real_position_mode:
                self.activate_position_mode()
            else:
                self.activate_velocity_mode()
        else:
            raise ValueError(f"Unsupported actuation mode: {mode}")
        # Update the mode attribute to reflect the current hardware state
        self.mode = mode

    def handle_hardware_error(self, _: Exception) -> None:
        """Handle hardware errors of the Maxon motor."""
        self.clear_faults()

    def _get_position_timed(self) -> tuple[float, float]:
        """Read the motor position, timing how long the read took.

        Returns:
            The position normalized in range [0, 1], and how long the read
            took, in seconds.
        """
        # perf_counter(), not time(): we gate on a 5 ms threshold, but time()
        # is ~15 ms coarse on Windows -- it can't resolve a 5 ms interval, so
        # a fast read could measure as 0 or ~15 ms and the gate would misfire.
        # perf_counter is sub-microsecond.
        t = time.perf_counter()
        position = float(self._get_position()[0])
        return position, time.perf_counter() - t

    def set_position_using_velocity_mode(
        self, target_position: float, tolerance: float = 0.01
    ) -> None:
        """Move to the target position using velocity-mode commands.

        Uses a control loop to check the position and stop when close enough.

        Args:
            target_position: Target position in range
                [position_min, position_max].
            tolerance: Tolerance for reaching the target position (in the
                same units as target_position).
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in set_position_using_velocity_mode"
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in set_position_using_velocity_mode"

        # Control loop
        while True:
            # Get current position (in range [0, 1])

            # To avoid stopping at the wrong position due to a delayed
            # measurement,
            # if a measurement takes too long, we ignore it and keep applying
            # the velocity command.
            current_position, delay = self._get_position_timed()
            while delay > self.MAX_POSITION_READ_DELAY_S:
                current_position, delay = self._get_position_timed()

            error = target_position - current_position

            # Check if close enough
            if abs(error) < tolerance:
                summary_logger.debug(
                    f"Target position reached. Current: {current_position:.4f},"
                    f" Target: {target_position:.4f}"
                )
                self._apply_velocity(0.0)  # Stop the motor
                break

            sign = np.sign(error)
            self._apply_velocity(
                sign * 1.0, normalized=False
            )  # low speed to avoid overshooting.

            # Wait briefly before checking again
            time.sleep(POLLING_TIME_S)

    # Set position is an advanced method of the EPOS library.
    # It can take a long time to execute, for this reason and the fact that we
    # use it only ones per episode during the reset,
    # we don't put a timeout on it.
    @synchronized
    def set_position(
        self,
        position: int,
        absolute: bool = True,
        immediately: bool = True,
    ) -> None:
        """Sets the position of the motor.

        Args:
            position: Position in encoder counts. (from 0 to counts_per_rev)
            absolute: If True, sets the position as absolute.
            immediately: If True, sets the position immediately.
        """
        # To set the position, we need to account for full revolutions.
        position_counts = self._get_position_counts()
        rounds = position_counts // self.counts_per_rev
        target_position = position + rounds * self.counts_per_rev

        ret = self.epos.VCS_MoveToPosition(
            self.keyhandle,
            self.NodeID,
            c_int(target_position),
            c_int(absolute),
            c_int(immediately),
            byref(self.error_code),
        )

        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to set position.",
            success_message="Position set successfully.",
        )

    @timeout(milliseconds=lambda self: self.timeout, strategy="thread")
    @synchronized
    def set_velocity(self, velocity: int) -> None:
        """Sets the velocity of the motor.

        Args:
            velocity: Velocity in rpm.
        """
        ret = self.epos.VCS_SetVelocityMust(
            self.keyhandle, self.NodeID, c_int(velocity), byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to set velocity.",
            success_message="Velocity set successfully.",
        )

    @timeout(milliseconds=lambda self: self.timeout, strategy="thread")
    @synchronized
    def set_current(self, current: int) -> None:
        """Sets the current of the motor.

        Args:
            current: Current in mA.
        """
        ret = self.epos.VCS_SetCurrentMust(
            self.keyhandle, self.NodeID, c_int(current), byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to set current.",
            success_message="Current set successfully.",
        )

    def _apply_command(
        self,
        command: ActuationCommand,
        wait: bool = False,
        tolerance: float = 0.01,
    ) -> dict:
        """Applies the actuation command to the motor.

        Args:
            command: Motor ID -> normalized value in [-1, 1].  The key is
                ignored; the first value in the dict is used.
            wait: Whether to wait for the actuator to reach the commanded state
            before returning.
            tolerance: Tolerance for reaching the target state (in the same
            units as the feedback).

        Raises:
            TimeoutError: If ``wait`` is True and the motor does not reach
                the commanded state within ``config.wait_timeout_s``.
        """
        if not command:
            # Base contract: an empty dict is valid and produces no output.
            return {}
        u = float(next(iter(command.values())))
        self._dispatch_normalized_command(u)
        if wait:
            self._wait_for_command(u, tolerance)
        return {}

    def _dispatch_normalized_command(self, command: float) -> None:
        """Dispatch one normalized command using the configured mode.

        Args:
            command: Normalized actuator command in the range ``[-1, 1]``.

        Raises:
            RuntimeError: If the actuator's current mode is unsupported.
        """
        if self.mode == "speed":
            self._apply_velocity(command)
        elif self.mode == "current":
            self._apply_current(command)
        elif self.mode == "position":
            self._apply_position(command)
        else:
            raise RuntimeError(f"Unhandled actuation mode: {self.mode}")

    def _command_reached(
        self, feedback: float, command: float, tolerance: float
    ) -> bool:
        """Return whether feedback is within the mode-specific tolerance.

        Args:
            feedback: Latest actuator feedback in the current mode's physical
                units.
            command: Normalized target command in the range ``[-1, 1]``.
            tolerance: Allowed normalized distance from the target.

        Returns:
            Whether the feedback is close enough to the requested command.

        Raises:
            RuntimeError: If the actuator's current mode is unsupported.
        """
        if self.mode == "speed":
            scale = self.max_actuation_speed
            target = command * scale
        elif self.mode == "current":
            scale = self.max_actuation_current
            target = command * scale
        elif self.mode == "position":
            scale = self.position_max - self.position_min
            target = self.position_min + (command + 1) / 2 * scale
        else:
            raise RuntimeError(f"Unhandled actuation mode: {self.mode}")
        return abs(feedback - target) < tolerance * scale

    def _wait_for_command(self, command: float, tolerance: float) -> None:
        """Wait until feedback reaches a command or its deadline expires.

        Args:
            command: Normalized target command in the range ``[-1, 1]``.
            tolerance: Allowed normalized distance from the target.

        Raises:
            TimeoutError: If feedback does not reach the command within the
                configured wait budget.
        """
        # A deadline prevents a mechanical block, encoder fault, or too-tight
        # tolerance from wedging the TinyROS callback forever.
        deadline = time.perf_counter() + self.wait_timeout_s
        while True:
            feedback = float(self.get_feedback()[0])
            if self._command_reached(feedback, command, tolerance):
                return
            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    "Maxon did not reach the commanded "
                    f"{self.mode} state within "
                    f"{self.wait_timeout_s:.2f}s (wait=True)."
                )
            time.sleep(POLLING_TIME_S)

    def _apply_velocity(
        self, command_norm: float, normalized: bool = True
    ) -> None:
        """Applies the actuation command to the motor.

        Args:
            command_norm: Speed normalized in [-1, 1].
            normalized: If True, command_norm is normalized in [-1, 1]. If
            False, command_norm is in rpm.
        """
        if normalized:
            max_rpm = int(self.max_actuation_speed)
            rpm = round(command_norm * max_rpm)
            rpm = int(np.clip(rpm, -max_rpm, max_rpm))
        else:
            rpm = int(command_norm)
        try:
            self.set_velocity(rpm)
        except Exception as e:
            assert (
                summary_logger is not None
            ), "summary_logger is None in _apply_velocity exception handler"
            summary_logger.warning(f"Error in set_velocity: {e}")

    def _apply_current(self, command_norm: float) -> None:
        """Apply current command.

        Args:
            command_norm: Current normalized in [-1, 1].
        """
        # Map normalized command to current in mA
        current_ma = round(command_norm * float(self.max_actuation_current))
        self.set_current(current_ma)

    def _apply_position(self, command_norm: float) -> None:
        """Apply position command.

        Args:
            command_norm: Position command normalized in [-1, 1].
        """
        # Rescale command from [-1, 1] to [position_min, position_max]
        alpha = (command_norm + 1) / 2.0
        target_position = self.position_min + alpha * (
            self.position_max - self.position_min
        )

        if self.use_real_position_mode:
            # Convert normalized position to encoder counts
            # target_position is in range [position_min, position_max]
            # We need to convert it to counts for set_position()
            position_count = int(target_position * self.counts_per_rev)
            self.set_position(position_count)
        else:
            self.set_position_using_velocity_mode(target_position)

    def _get_feedback(self) -> np.ndarray:
        if self.mode == "speed":
            return self._get_velocity_filtered()
        elif self.mode == "current":
            return self._get_current()
        elif self.mode == "position":
            return self._get_position()
        else:
            raise RuntimeError(f"Unhandled actuation mode: {self.mode}")

    @timeout(milliseconds=lambda self: self.timeout, strategy="thread")
    @synchronized
    def _get_velocity(self) -> int:
        """Gets the current speed of the motor."""
        ret = self.epos.VCS_GetVelocityIs(
            self.keyhandle,
            self.NodeID,
            byref(self.velocity),
            byref(self.error_code),
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to get feedback from motor.",
            success_message="Feedback retrieved successfully.",
        )
        return int(self.velocity.value)  # in rpm

    def _get_velocity_filtered(self) -> np.ndarray:
        """Gets the current speed of the motor.

        Returns:
            np.ndarray: Current speed in rpm (unnormalized).
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorMaxon _get_velocity"
        # Read once
        v = self._get_velocity()

        # --- Minimal outlier filter (re-read once, then fall back to last good)
        # ---
        threshold = int(self._vel_outlier_factor * self.max_actuation_speed)
        if abs(v) > threshold:
            episodic_logger.warning(
                f"Implausible velocity sample {v} rpm (> {threshold});"
                " re-reading once."
            )
            # re-read once
            v = self._get_velocity()
            if abs(v) > threshold:
                episodic_logger.warning(
                    f"Dropping velocity outlier {v} rpm; using last good"
                    f" {self._last_good_velocity} rpm."
                )
                v = int(self._last_good_velocity)

        self._last_good_velocity = v
        return np.array([float(v)], dtype=float)

    @timeout(milliseconds=lambda self: self.timeout, strategy="thread")
    @synchronized
    def _get_current(self) -> np.ndarray:
        """Read motor current.

        Returns:
            np.ndarray: Current in mA (unnormalized).
        """
        ret = self.epos.VCS_GetCurrentIs(
            self.keyhandle,
            self.NodeID,
            byref(self.current),
            byref(self.error_code),
        )

        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to read motor current.",
            success_message="Current feedback retrieved successfully.",
        )

        current_ma = int(self.current.value)

        return np.array([float(current_ma)], dtype=float)

    # Get position is used only to verify that the motor arrived at the target
    # position during reset,
    # no real need for a timeout on it.
    @synchronized
    def _get_position_counts(self) -> int:
        """Read motor position in encoder counts.

        Returns:
            int: Position in encoder counts.
        """
        ret = self.epos.VCS_GetPositionIs(
            self.keyhandle,
            self.NodeID,
            byref(self.position),
            byref(self.error_code),
        )

        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to read motor position.",
            success_message="Position feedback retrieved successfully.",
        )
        position_counts = int(self.position.value)
        return position_counts

    def _get_position(self) -> np.ndarray:
        """Read motor position.

        Returns:
            np.ndarray: Position normalized in range [0, 1].
        """
        position_counts = self._get_position_counts()

        # Normalize absolute encoder value to [0, 1]
        normalized_0_1 = float(
            (position_counts % self.counts_per_rev) / float(self.counts_per_rev)
        )

        return np.array([normalized_0_1], dtype=float)

    def _select_epos_ports(self) -> list[str]:
        """Enumerate the EPOS port names the library exposes for this motor.

        The EPOS library addresses FTDI devices by its own D2XX enumeration
        index ("USB0", "USB1", ...), which is independent of the kernel's
        ``/dev/ttyUSBN`` numbering. The library also filters to EPOS2 devices,
        so the GSV-3USB torque amplifiers (also FTDI) never appear here. We use
        this instead of parsing the tty number, which silently produces an
        invalid port name (e.g. "USB3") whenever the two indices diverge.

        Returns:
            The valid EPOS port names, in library order (e.g. ``["USB0"]``).
        """
        return _enumerate_epos_ports(
            self.epos,
            device_name=self.device_name,
            protocol_stack_name=self.protocol_stack_name,
            interface_name=self.interface_name,
            error_code=self.error_code,
        )

    @classmethod
    def detect_port(cls) -> list[str]:
        """Detect the EPOS port name of each connected controller.

        The controller is addressed over D2XX and has no ``/dev/tty*`` node,
        so it is enumerated through the EPOS library, which reports its own
        port names and lists only EPOS devices. The library is a rig-level
        install, so its path and the device/protocol names come from the
        config defaults rather than a caller. Has no side effects -- it
        never opens a device.

        Returns:
            One EPOS port name per controller, e.g. ``["USB0"]``. Empty if
            none are connected or the EPOS library is not installed.
        """
        library_path = ActuatorConfigMaxon.epos_library_path
        if not os.path.exists(library_path):
            return []
        return _enumerate_epos_ports(
            CDLL(library_path),
            device_name=ActuatorConfigMaxon.device_name,
            protocol_stack_name=ActuatorConfigMaxon.protocol_stack_name,
            interface_name=_EPOS_INTERFACE_NAME,
            error_code=c_uint(),
        )

    def stop(self) -> None:
        """Stop the motor."""
        self.apply({self.NodeID: 0.0})

    def close(self) -> None:
        """Close the connection to the device and put it into a safe state.

        Shutdown must never block on the per-instance synchronization lock. A
        control call that overran its timeout under ``strategy="thread"`` leaks
        that lock (the worker thread keeps running and never releases it), and a
        lock-blocked ``close()`` would leave the motor spinning at its last
        EPOS setpoint — the controller holds the last velocity until it is
        explicitly told otherwise. We therefore take the lock with a bounded
        wait and, whether or not we get it, issue a best-effort
        zero-velocity + disable + close using the raw EPOS calls (bypassing the
        ``@synchronized`` / ``@timeout`` wrappers) so the power stage is always
        commanded off.
        """
        if not getattr(self, "keyhandle", None):
            return

        lock = getattr(self, "_synchronization_lock", None)
        acquired = (
            lock.acquire(timeout=self.wait_timeout_s)
            if lock is not None
            else False
        )
        try:
            # Raw, best-effort EPOS calls: each is guarded so that a failure
            # (or a hung worker still touching the handle) cannot prevent the
            # subsequent, more important, safety steps from running.
            for call in (
                lambda: self.epos.VCS_SetVelocityMust(
                    self.keyhandle,
                    self.NodeID,
                    c_int(0),
                    byref(self.error_code),
                ),
                lambda: self.epos.VCS_SetDisableState(
                    self.keyhandle, self.NodeID, byref(self.error_code)
                ),
                lambda: self.epos.VCS_CloseDevice(
                    self.keyhandle, byref(self.error_code)
                ),
            ):
                try:
                    call()
                except Exception:  # Best effort; continue remaining cleanup.
                    pass
            self.keyhandle = None
        finally:
            if acquired and lock is not None:
                lock.release()

    def __del__(self) -> None:
        """Destructor method for the actuators."""
        # Best-effort cleanup; ignore all exceptions in destructor.
        try:
            self.close()
        except Exception:
            # Best-effort cleanup; ignore all exceptions in destructor.
            pass

    @synchronized
    def activate_current_mode(self) -> None:
        """Activates 'Current Mode'."""
        ret = self.epos.VCS_ActivateCurrentMode(
            self.keyhandle, self.NodeID, byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to activate current mode.",
            success_message="Current mode activated successfully.",
        )

    @synchronized
    def activate_velocity_mode(self) -> None:
        """Activates 'Velocity Mode'."""
        ret = self.epos.VCS_ActivateVelocityMode(
            self.keyhandle, self.NodeID, byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to activate velocity mode.",
            success_message="Velocity mode activated successfully.",
        )

    @synchronized
    def activate_position_mode(self) -> None:
        """Activates 'Position Mode'."""
        ret = self.epos.VCS_ActivateProfilePositionMode(
            self.keyhandle, self.NodeID, byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to activate position mode.",
            success_message="Position mode activated successfully.",
        )

        ret = self.epos.VCS_SetPositionProfile(
            self.keyhandle,
            self.NodeID,
            # velocity (rpm) at which the motor approaches the target position
            c_int(300),
            # acceleration (rpm/s) at which the motor approaches the target
            c_int(600),
            # deceleration (rpm/s) at which the motor approaches the target
            c_int(600),
            byref(self.error_code),
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to set position profile.",
            success_message="Position profile set successfully.",
        )

    @synchronized
    def set_enable_state(self) -> None:
        """Sets the enable state of the motor."""
        ret = self.epos.VCS_SetEnableState(
            self.keyhandle, self.NodeID, byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to set enable state.",
            success_message="Enable state set successfully.",
        )

    @synchronized
    def set_disable_state(self) -> None:
        """Sets the disable state of the motor."""
        ret = self.epos.VCS_SetDisableState(
            self.keyhandle, self.NodeID, byref(self.error_code)
        )
        self.handle_maxon_returns(
            ret=ret,
            error_code=self.error_code,
            error_msg="Failed to set disable state.",
            success_message="Disable state set successfully.",
        )

    @synchronized
    def read_device_errors(self, tag: str = "") -> None:
        """Read (without clearing) EPOS device error history."""
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorMaxon read_device_errors"

        nb = c_ushort(0)
        device_error = c_uint(0)

        ret = self.epos.VCS_GetNbOfDeviceError(
            self.keyhandle,
            self.NodeID,
            byref(nb),
            byref(self.error_code),
        )

        if ret == 0:
            summary_logger.error("Failed to get number of device errors.")
            return

        if nb.value == 0:
            summary_logger.debug(f"[{tag}] No device errors.")
            return

        summary_logger.warning(f"[{tag}] EPOS reports {nb.value} error(s):")

        for i in range(1, nb.value + 1):
            ret = self.epos.VCS_GetDeviceErrorCode(
                self.keyhandle,
                self.NodeID,
                c_ushort(i),
                byref(device_error),
                byref(self.error_code),
            )

            if ret:
                summary_logger.warning(
                    f"[{tag}] Error[{i}] = 0x{device_error.value:08X}"
                )

    def _set_loggers(self) -> None:
        """Set up the summary and episodic loggers for the actuator."""
        global summary_logger, episodic_logger
        summary_logger, episodic_logger = self.get_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorMaxon _set_loggers"
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorMaxon _set_loggers"

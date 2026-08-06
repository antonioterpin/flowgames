"""Simulated MyActuator CAN motor implementation."""

import numpy as np

from flowgames.actuation.actuator import ActuationCommand
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.sim.ideal import ActuatorSim


class ActuatorSimMyActuator(ActuatorSim):
    """Simulated actuator implementation for MyActuator CAN motors.

    Inherits from ActuatorSim and stores feedback as a dict keyed by motor_id,
    following the same pattern as the hardware implementation.
    """

    def __init__(self, config: ActuatorConfigMyActuator) -> None:
        """Initializes the simulated MyActuator actuator.

        Args:
            config: The configuration for the actuator.
        """
        super().__init__(config)
        self.config = config
        # config.__post_init__ guarantees motor_ids is a non-None tuple.
        self.motor_ids: list[int] = list(
            config.motor_ids  # pyright: ignore[reportArgumentType]
        )
        # Speed per motor_id, kept separate from the base ``_feedback``
        # numpy array cache (which ``Actuator.get_feedback`` overwrites via
        # ``_get_feedback``); sharing one attribute made ``_apply_command``
        # index that array by CAN id and crash.
        self._speed_by_id: dict[int, float] = {
            mid: 0.0 for mid in self.motor_ids
        }
        self._summary_logger.info(
            "Initialized simulated MyActuator with motors on CAN IDs:"
            f" {self.motor_ids}."
        )

    def _remap_command(self, command: ActuationCommand) -> ActuationCommand:
        """Remap 0-based positional keys to CAN motor IDs when needed.

        Agents and the controller send commands keyed by positional index
        (0, 1, 2, ...). A command is treated as motor-ID-keyed only when
        *every* key is a valid configured motor ID; otherwise it is
        treated as positional and remapped through ``self.motor_ids``.

        Args:
            command:
                Command dict with keys as either motor IDs
                or positional indices.

        Returns:
            Command dict with motor IDs as keys.
        """
        if not command:
            return command
        if all(k in self.motor_ids for k in command):
            return command
        return {
            self.motor_ids[k]: v
            for k, v in command.items()
            if k < len(self.motor_ids)
        }

    def _channel_payload(self, command: ActuationCommand) -> dict[str, float]:
        """Full physical output pushed to the simulated water channel.

        Speed in RPM per configured motor, keyed by the CAN id as a string
        (RPC-serialisable). Teams command disjoint id subsets of this one
        node and the channel replaces the actuator's entry wholesale on
        every push, so the payload is the complete post-command state: a
        subset push cannot erase the other teams' motors, and the channel
        law can attribute every motor's trajectory.

        Args:
            command: The applied command (already folded into the state).

        Returns:
            Mapping of CAN id (string) to the motor's speed in RPM.
        """
        del command  # the stored state already reflects the applied subset
        return {
            str(motor_id): float(rpm)
            for motor_id, rpm in zip(self.motor_ids, self._get_feedback())
        }

    def _get_feedback(self) -> np.ndarray:
        """Get feedback in RPM for all motors in motor_ids order.

        The sim is an ideal tracker, so feedback is the applied normalized
        command scaled by ``max_actuation_speed`` -- i.e. RPM, the same unit
        the hardware backend reports. Keeping the unit consistent across sim
        and hardware lets downstream consumers (and the viewer) behave
        identically on both backends.

        Returns:
            np.ndarray: Speed feedback in RPM per motor, shape (n_motors,).
        """
        max_speed = self.config.max_actuation_speed
        if isinstance(max_speed, (int, float)):
            maxes = [float(max_speed)] * len(self.motor_ids)
        else:
            maxes = [float(m) for m in max_speed]
        return np.array(
            [
                self._speed_by_id.get(mid, 0.0) * maxes[i]
                for i, mid in enumerate(self.motor_ids)
            ],
            dtype=float,
        )

    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Apply the command to the actuators.

        Args:
            command:
                Motor ID or positional index -> normalized value in [-1, 1].
            wait:
                Whether to wait for the command to take effect before
                returning. In simulation, this has no effect.

        Returns:
            An empty dict, matching the base actuator contract.
        """
        # Remap positional indices to motor IDs if needed
        remapped_command = self._remap_command(command)
        # Store feedback for each commanded motor
        for motor_id, value in remapped_command.items():
            if motor_id in self.motor_ids:
                self._speed_by_id[motor_id] = value
        self._episodic_logger.debug(
            f"Set simulated MyActuator to: {self._speed_by_id}"
        )
        return {}

    def set_mode(self, mode: str) -> None:
        """Set the actuation mode.

        Note:
            In simulation, this is just for logging purposes.
            MyActuator only supports "speed" mode.

        Args:
            mode: The actuation mode to set (e.g., "speed").
        """
        if mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for MyActuator. "
                "Only 'speed' mode is supported."
            )
        self._summary_logger.info(
            f"Setting simulated MyActuator mode to: {mode}"
        )

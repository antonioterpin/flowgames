"""Simulated MyActuator CAN motor implementation."""

from typing import cast

import numpy as np

from flowgames.actuation.actuator import ActuationCommand
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.sim.ideal import ActuatorSim


class ActuatorSimMyActuator(ActuatorSim):
    """Simulated actuator implementation for MyActuator CAN motors.

    Stores per-motor command state keyed by CAN motor ID.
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
        self.feedback_motor_ids = list(
            cast(tuple[int, ...], config.feedback_motor_ids)
        )
        self._speed_by_id: dict[int, float] = {
            mid: 0.0 for mid in self.motor_ids
        }
        self._current_by_id = {mid: 0.0 for mid in self.motor_ids}
        self._position_by_id = {mid: 0.0 for mid in self.motor_ids}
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

        Publish the complete motor-speed state in RPM, keyed by CAN ID,
        because each push replaces the channel entry and must preserve
        motors omitted from a subset command.

        Args:
            command: The applied command (already folded into the state).

        Returns:
            Mapping of CAN id (string) to the motor's speed in RPM.
        """
        if self.mode != "speed":
            raise ValueError(
                "The simulated water channel requires speed mode (RPM)."
            )
        del command  # the stored state already reflects the applied subset
        return {
            str(motor_id): float(rpm)
            for motor_id, rpm in zip(self.motor_ids, self._get_all_feedback())
        }

    def _get_feedback(self) -> np.ndarray:
        """Return selected motor feedback in the configured order."""
        values = self._get_all_feedback()
        return values[
            [self.motor_ids.index(mid) for mid in self.feedback_motor_ids]
        ]

    def _get_all_feedback(self) -> np.ndarray:
        """Return ideal RPM, mA or revolutions from encoder zero.

        Tracks commanded targets without motor dynamics or quantization.

        Returns:
            Physical feedback in configured motor order.
        """
        if self.mode == "position":
            return np.array(
                [self._position_by_id[mid] for mid in self.motor_ids]
            )
        if self.mode == "current":
            return np.array(
                [
                    self._current_by_id[mid] * cap
                    for mid, cap in zip(
                        self.motor_ids,
                        cast(
                            tuple[float, ...], self.config.max_actuation_current
                        ),
                    )
                ]
            )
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
            An empty dict.
        """
        remapped_command = self._remap_command(command)
        if (wait or self.mode == "position") and any(
            mid not in self.feedback_motor_ids for mid in remapped_command
        ):
            raise ValueError(
                "wait=True and position commands require feedback_motor_ids "
                "to include every addressed motor."
            )
        for motor_id, value in remapped_command.items():
            if self.mode == "position":
                index = self.motor_ids.index(motor_id)
                low = cast(tuple[float, ...], self.config.position_min)[index]
                high = cast(tuple[float, ...], self.config.position_max)[index]
                self._position_by_id[motor_id] = low + (value + 1) / 2 * (
                    high - low
                )
            elif self.mode == "current":
                self._current_by_id[motor_id] = value
            else:
                self._speed_by_id[motor_id] = value
        command_state = {
            "speed": self._speed_by_id,
            "current": self._current_by_id,
            "position": self._position_by_id,
        }[self.mode]
        self._episodic_logger.debug(
            f"Set simulated MyActuator to: {command_state}"
        )
        return {}

    def set_mode(self, mode: str) -> None:
        """Select speed (RPM), current (mA), or position (revolutions) control.

        Args:
            mode: One of "speed", "current", or "position".

        Raises:
            ValueError: If the mode is unsupported.
        """
        if mode not in ("speed", "current", "position"):
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for MyActuator."
            )
        if mode != self.mode:
            self.stop()
            self.mode = mode
            self._feedback = np.zeros(0)
        self._summary_logger.info(
            f"Setting simulated MyActuator mode to: {mode}"
        )

    def stop(self) -> None:
        """Halt speed/current and retain position; never command a midpoint."""
        self._speed_by_id.update(dict.fromkeys(self.motor_ids, 0.0))
        self._current_by_id.update(dict.fromkeys(self.motor_ids, 0.0))
        if self._channel_client is not None:
            self._channel_client.close()
            self._channel_client = None

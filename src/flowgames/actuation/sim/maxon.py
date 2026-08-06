"""Simulated Maxon actuator implementation."""

import numpy as np

from flowgames.actuation.actuator import ActuationCommand
from flowgames.actuation.hw.maxon.config import ActuatorConfigMaxon
from flowgames.actuation.sim.ideal import ActuatorSim


class ActuatorSimMaxon(ActuatorSim):
    """Simulated actuator implementation for Maxon motors.

    Inherits from ActuatorSim and initializes feedback array for single motor.
    """

    def __init__(self, config: ActuatorConfigMaxon) -> None:
        """Initializes the simulated Maxon actuator.

        Args:
            config: The configuration for the actuator.
        """
        super().__init__(config)
        self.config = config
        # We use a single-element array for feedback
        self._feedback = np.zeros(1)
        # The applied normalized command, kept separate from the base
        # ``_feedback`` cache: ``Actuator.get_feedback`` writes the
        # (scaled) ``_get_feedback`` result back into that cache, so
        # deriving the scaled value from it would compound the scale on
        # every read.
        self._applied = np.zeros(1)
        self._summary_logger.info(
            f"Initialized simulated Maxon actuator on node {config.node_id}."
        )

    def _get_feedback(self) -> np.ndarray:
        """Feedback in the hardware unit: RPM in speed mode.

        The sim is an ideal tracker, so speed feedback is the applied
        normalized command scaled by ``max_actuation_speed`` -- RPM, the
        unit the EPOS reports (see :mod:`flowgames.actuation.units`).
        The current and position modes keep the raw command echo: the
        sim models no plant for them.

        Returns:
            np.ndarray: Speed feedback in RPM, shape (1,).
        """
        if self.mode == "speed":
            return self._applied * float(self.config.max_actuation_speed)
        return self._applied.copy()

    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Apply the command to the actuators.

        Args:
            command: Motor ID -> normalized value in [-1, 1].
            wait: Whether to wait for the command to take effect before
                returning. In simulation, this has no effect.

        Returns:
            dict: Contains the command and topic for publishing.
        """
        self._applied[0] = next(iter(command.values()))
        self._episodic_logger.debug(
            f"Set simulated Maxon actuator to: {self._applied}"
        )

        # Return publish data
        publish_data = {
            self.config.sim_publish_topic: dict(command),
        }
        return publish_data

    def set_mode(self, mode: str) -> None:
        """Set the actuation mode.

        Note: In simulation, this is just for logging purposes and does not
        affect the behavior of the actuator. Maxon supports "speed", "current",
        and "position" modes.

        Args:
            mode:
                The actuation mode to set
                (e.g., "speed", "current", "position").
        """
        if mode not in ("speed", "current", "position"):
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for Maxon actuator. "
                f"Supported modes are: ['speed', 'current', 'position']"
            )
        self._summary_logger.info(
            f"Setting simulated Maxon actuator mode to: {mode}"
        )

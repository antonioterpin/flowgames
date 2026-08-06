"""Simulated Apisqueen actuator implementation."""

import numpy as np

from flowgames.actuation.actuator import ActuationCommand
from flowgames.actuation.hw.apisqueen.config import ActuatorConfigApisqueen
from flowgames.actuation.sim.ideal import ActuatorSim


class ActuatorSimApisqueen(ActuatorSim):
    """Simulated actuator implementation for Apisqueen motors.

    Feedback is the applied throttle command. The hardware ESC reports
    RPM for a throttle command, so its feedback is not comparable to the
    command in any unit; node configs declare that
    (``publish_feedback: false`` / ``feedback: false``) and no consumer
    overlays it, on either backend.
    """

    def __init__(self, config: ActuatorConfigApisqueen) -> None:
        """Initializes the simulated Apisqueen actuator.

        Args:
            config: The configuration for the actuator.
        """
        super().__init__(config)
        self.config = config
        # Initialize feedback array with zeros for each actuator
        self._feedback = np.zeros(config.n_actuators)
        self._summary_logger.info(
            "Initialized simulated Apisqueen actuator with"
            f" {config.n_actuators} motors."
        )

    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Apply the command to the actuators.

        Args:
            command: Motor ID -> normalized value in [-1, 1].
            wait: Whether to wait for the command to take effect before
                returning. In simulation, this has no effect.

        Returns:
            dict: Contains the command and topic for publishing (if configured).
        """
        # Apisqueen does not provide feedback, so we just log the command
        self._episodic_logger.debug(f"Applied Apisqueen command: {command}")

        # Return publish data if configured
        publish_data = {
            self.config.sim_publish_topic: dict(command),
        }
        return publish_data

    def set_mode(self, mode: str) -> None:
        """Set the actuation mode.

        Note:
            In simulation, this is just for logging purposes.
            Apisqueen only supports "speed" mode.

        Args:
            mode: The actuation mode to set (e.g., "speed").
        """
        if mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for Apisqueen actuator. "
                "Only 'speed' mode is supported."
            )
        self._summary_logger.info(
            f"Setting simulated Apisqueen actuator mode to: {mode}"
        )

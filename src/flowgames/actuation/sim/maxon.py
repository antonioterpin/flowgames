"""Simulated Maxon actuator implementation."""

import goggles as gg
import numpy as np

from flowgames.actuation.actuator import ActuationCommand
from flowgames.actuation.hw.maxon.config import ActuatorConfigMaxon
from flowgames.actuation.sim.ideal import ActuatorSim

general_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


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
        global general_logger
        general_logger, _ = self.get_loggers()
        assert (
            general_logger is not None
        ), "general_logger is None in ActuatorSimMaxon __init__"
        general_logger.info(
            f"Initialized simulated Maxon actuator on node {config.node_id}."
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
            dict: Contains the command and topic for publishing.
        """
        global episodic_logger
        _, episodic_logger = self.get_loggers()
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorSimMaxon _apply_command"
        self._feedback[0] = next(iter(command.values()))
        episodic_logger.debug(
            f"Set simulated Maxon actuator to: {self._feedback}"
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
        global general_logger
        general_logger, _ = self.get_loggers()
        assert (
            general_logger is not None
        ), "general_logger is None in ActuatorSimMaxon set_mode"
        if mode not in ("speed", "current", "position"):
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for Maxon actuator. "
                f"Supported modes are: ['speed', 'current', 'position']"
            )
        general_logger.info(f"Setting simulated Maxon actuator mode to: {mode}")

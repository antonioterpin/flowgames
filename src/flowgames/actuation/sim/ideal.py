"""Implementation of the Actuator interface in simulation."""

import goggles as gg
import numpy as np

from flowgames.actuation.actuator import (
    ActuationCommand,
    Actuator,
    ActuatorConfig,
)

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


class ActuatorSim(Actuator):
    """Simulated actuator implementation."""

    hw: bool = False

    def __init__(self, config: ActuatorConfig) -> None:
        """Initializes the simulated actuator.

        Args:
            config: The configuration for the actuator.
        """
        super().__init__(config)
        self._set_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorSim __init__"
        summary_logger.info("Initialized simulated actuator.")

    def _get_feedback(self) -> np.ndarray:
        """Get the feedback of the actuators.

        Returns:
            np.ndarray: The feedback of the actuators.
        """
        return self._feedback.copy()

    def _apply_command(self, command: ActuationCommand, wait: bool = False) -> dict:
        """Apply the command to the actuators.

        Args:
            command: Motor ID -> normalized value.  The value for key ``k``
                is scattered into ``feedback[k]`` so feedback is aligned
                by key (deterministic, order-independent), not by
                ``.values()`` insertion order.  An empty dict yields empty
                feedback.
            wait: Whether to wait for the command to take effect before
            returning. In simulation, this has no effect.

        Returns:
            dict: Contains the command and topic for publishing (if configured).
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorSim _apply_command"
        if command:
            feedback = np.zeros(max(command) + 1, dtype=float)
            for motor_id, value in command.items():
                feedback[motor_id] = value
            self._feedback = feedback
        else:
            self._feedback = np.zeros(0, dtype=float)
        episodic_logger.debug(f"Set simulated actuator value to: {self._feedback}")

        # Return publish data
        publish_data = {
            self.config.sim_publish_topic: dict(command),
        }
        return publish_data

    def stop(self) -> None:
        """Stop the actuators."""
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorSim stop"
        self._apply_command({i: 0.0 for i in range(len(self._feedback))})
        episodic_logger.debug("Stopped simulated actuator.")

    def set_mode(self, mode: str) -> None:
        """Set the actuation mode.

        Note: In simulation, this is just for logging purposes and does not
        affect the behavior of the actuator.

        Args:
            mode: The actuation mode to set (e.g. "speed", "current", or
            "position").
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorSim set_mode"
        summary_logger.info(f"Setting simulated actuator mode to: {mode}")

    def _set_loggers(self) -> None:
        """Set up the summary and episodic loggers for the actuator."""
        global summary_logger, episodic_logger
        summary_logger, episodic_logger = self.get_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuatorSim _set_loggers"
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in ActuatorSim _set_loggers"

    @classmethod
    def detect_port(cls) -> list[str]:
        """Detect the port for the actuator.

        Returns:
            list[str]: List of detected ports. Empty list if no port is found.
        """
        # In simulation, we do not have actual ports
        return []

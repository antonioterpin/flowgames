"""Implementation of the Actuator interface in simulation."""

import time

import goggles as gg
import numpy as np

from flowgames import settings
from flowgames.actuation.actuator import (
    ActuationCommand,
    Actuator,
    ActuatorConfig,
)
from flowgames.sim_water_channel.rpc import ChannelStateClient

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

        # Push-based coupling (sim-only): when settings.CHANNEL_RPC is set, each
        # applied command is pushed to the water channel under this actuator's
        # name. Connected lazily on first apply; None means uncoupled.
        self._channel_client: ChannelStateClient | None = None

    def _get_feedback(self) -> np.ndarray:
        """Get the feedback of the actuators.

        Returns:
            np.ndarray: The feedback of the actuators.
        """
        return self._feedback.copy()

    def wait_for_next_feedback(self) -> None:
        """Sleep until the next feedback sample is due, dropping missed ticks.

        Minimum-interval sleep re-stamped from the actual wake time (the
        ``TorqueSensorSim.read_measurement`` pattern): the sleep is
        ``period - (now - last)``, so it is **bounded by one period** and can
        never itself open a gap larger than ``period``. After a stall the
        elapsed interval already exceeds the period, the sleep is skipped, and
        exactly one sample is produced -- missed ticks are dropped, never
        replayed as a burst. The launcher's absolute-grid gate keeps the
        long-run rate; this only throttles catch-up. The command path
        (``get_feedback``) is never paced.
        """
        if self._feedback_period_s <= 0.0:
            return
        now = time.perf_counter()
        if self._last_paced_feedback_ts > 0.0:
            wait = self._feedback_period_s - (
                now - self._last_paced_feedback_ts
            )
            if wait > 0.0:
                time.sleep(wait)
        self._last_paced_feedback_ts = time.perf_counter()

    def apply(self, command: ActuationCommand, wait: bool = False) -> dict:
        """Apply the command and, when coupled, push it to the water channel.

        The pushed value is the command's values ordered by motor id (a plain
        list of floats, kept RPC-serialisable), stored under this actuator's
        name so ``update_state_fn`` can read it.

        Args:
            command: Motor ID -> normalized value in [-1, 1].
            wait: Unused in simulation.

        Returns:
            dict: The base class's publish data.
        """
        result = super().apply(command, wait=wait)
        if settings.CHANNEL_RPC is not None:
            if self._channel_client is None:
                self._channel_client = ChannelStateClient(
                    settings.CHANNEL_RPC, name=f"{self.config.name}_channel"
                )
            self._channel_client.set_actuators(
                {self.config.name: [float(command[k]) for k in sorted(command)]}
            )
        return result

    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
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
        episodic_logger.debug(
            f"Set simulated actuator value to: {self._feedback}"
        )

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
        if self._channel_client is not None:
            self._channel_client.close()
            self._channel_client = None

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

"""Actuator commands, feedback, discovery, and lifecycle interface."""

import math
from abc import abstractmethod

import goggles as gg
import numpy as np

from flowgames.actuation.config import (
    ActuationMode,
    ActuatorConfig,
    ActuatorModelName,
)
from flowgames.actuation.factory import (
    get_actuator,
    get_actuator_config_from_dict,
)
from flowgames.actuation.models import (
    ACTUATOR_MODELS,
    SIM_ACTUATOR_MODELS,
    ActuatorModel,
)
from flowgames.component import Component
from flowgames.logging import get_loggers
from flowgames.settings import RUN_ON_HARDWARE

__all__ = [
    "ACTUATOR_MODELS",
    "SIM_ACTUATOR_MODELS",
    "ActuationCommand",
    "ActuationMode",
    "Actuator",
    "ActuatorConfig",
    "ActuatorModel",
    "ActuatorModelName",
    "get_actuator",
    "get_actuator_config_from_dict",
]

# Motor ID -> normalized value in [-1, 1]. Empty commands produce no output.
ActuationCommand = dict[int, float]


class Actuator(Component):
    """A class to control the actuators."""

    hw: bool = RUN_ON_HARDWARE

    def __init__(self, config: ActuatorConfig) -> None:
        """Initializes the Actuator class.

        Args:
            config: The configuration for the actuator.
        """
        self.set_loggers()
        self.config = config
        self.mode = config.actuation_mode
        self._feedback = np.zeros(0)
        # Sim-only self-pacing of the periodic feedback read (see
        # ``wait_for_next_feedback``). Hardware ignores these -- it is paced
        # by its bus I/O. Kept on the base so the launcher sets the period
        # without branching on the backend.
        self._feedback_period_s: float = 0.0
        self._last_paced_feedback_ts: float = 0.0

        # Dump configuration
        self._summary_logger.info(
            f"Initialization completed for actuator: {self.config.name}, with"
            f" params {self.config}."
        )

    @abstractmethod
    def stop(self) -> None:
        """Stop the actuators."""

    @abstractmethod
    def set_mode(self, mode: ActuationMode) -> None:
        """Set the actuation mode.

        Args:
            mode: The actuation mode to set (e.g., "speed", "current", or
            "position").
        """

    @abstractmethod
    def _get_feedback(self) -> np.ndarray:
        """Get the feedback of the actuators.

        Returns:
            np.ndarray: The feedback of the actuators.
        """

    @abstractmethod
    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Apply the actuation command to the actuators.

        Args:
            command: Motor ID -> normalized value in [-1, 1].  How IDs are
                interpreted is actuator-specific (CAN ID, position index, ...).
            wait: Whether to wait for the actuator to reach the commanded state
            before returning.

        Returns:
            dict: Data to publish. Hardware components should return an empty
                dict. Simulation components should return a dict with the
                command and topic.
        """

    def apply(self, command: ActuationCommand, wait: bool = False) -> dict:
        """Apply the actuation command to the actuators.

        Args:
            command: Motor ID -> normalized value in [-1, 1].  A subset of
                configured motors may be addressed; unlisted motors are left
                unchanged.  An empty dict is valid.
            wait: Whether to wait for the actuator to reach the commanded state
            before returning.

        Returns:
            dict: Data to publish. Hardware components return an empty dict.
                Simulation components return a dict with the command and topic.
        """
        self._episodic_logger.debug(f"Sending actuation command: {command}")
        if any(not math.isfinite(v) or abs(v) > 1.0 for v in command.values()):
            raise ValueError(
                f"Command {command} is not within the valid range "
                "[-1.0, 1.0] (NaN/inf are rejected)."
            )
        return self._apply_command(command, wait=wait)

    def get_feedback(self, *, require_fresh: bool = False) -> np.ndarray:
        """Return a copy of the actuator feedback.

        Args:
            require_fresh: Propagate read errors instead of returning the
                last cached sample.
        """
        try:
            self._feedback = self._get_feedback()
        except Exception as e:
            if require_fresh:
                raise
            self._episodic_logger.warning(
                f"Failed to get actuation values: {e}, node"
                f" '{self.config.name}'"
            )
        return self._feedback.copy()

    def set_feedback_period(self, period_s: float) -> None:
        """Set the period for self-paced feedback reads (seconds).

        Only the simulation backend uses this (see
        ``wait_for_next_feedback``); hardware is paced by its bus I/O. Stored
        on the base so the launcher can set it without branching on the
        backend. A non-positive value disables pacing.

        Args:
            period_s: Target interval between feedback samples, in seconds.
        """
        self._feedback_period_s = max(0.0, float(period_s))

    def wait_for_next_feedback(self) -> None:
        """Block until the next feedback sample is due (simulation pacing).

        No-op on hardware, which is paced by its bus I/O. The simulation
        backend overrides this to sleep until the next sample, so the publish
        loop is sensor-paced and cannot replay a burst of feedback after a
        stall.
        """

    @classmethod
    @abstractmethod
    def detect_port(cls) -> list[str]:
        """Detect the port of each connected controller.

        A port is whatever the driver opens: a device path for serial
        controllers, a library-assigned name for controllers addressed
        through a vendor SDK. Bus-addressed controllers have no port and
        return an empty list -- see :meth:`detect_channel`.

        Returns:
            One port per controller, in driver order. Empty when none are
            connected.
        """

    @classmethod
    def detect_channel(cls) -> list[str]:
        """Detect the bus channel of each connected controller.

        Only bus-addressed controllers (CAN) override this; a controller
        reached through a port returns an empty list.

        Returns:
            One channel index per controller, in driver order. Empty when
            none are connected.
        """
        return []

    @abstractmethod
    def _set_loggers(self) -> None:
        """Set the loggers for the actuator."""

    def set_loggers(
        self,
    ) -> None:
        """Set the loggers for the actuator."""
        summary, episodic = get_loggers()
        if summary is not None and episodic is not None:
            self._summary_logger = summary
            self._episodic_logger = episodic
        else:
            self._summary_logger = gg.get_logger(
                "flowgames.actuation.actuator",
                scope="flowgames.actuation.actuator",
                with_metrics=True,
            )
            self._episodic_logger = self._summary_logger
        self._set_loggers()

    def get_loggers(
        self,
    ) -> tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
        """Get the loggers for the actuator.

        Returns:
            tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
                The summary and episodic loggers.
        """
        return self._summary_logger, self._episodic_logger

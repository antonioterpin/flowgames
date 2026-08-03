"""Actuator control interface for FlowGames actuation systems.

This module provides a unified API for controlling actuators
in both hardware and simulation environments.
The interface abstracts away the underlying implementation details,
allowing seamless switching between real hardware and simulated actuators.

## Core components

### ActuatorConfig
Configuration dataclass that defines actuator system parameters:
- Serial communication settings (port, baud rate)
- Physical constraints (number of actuators, maximum actuation)
- Actuation semantics (`actuation_mode`, e.g. speed, current, position)
- Operational limits (retry attempts)

### Actuator (abstract base class)
Main interface for actuator control with methods for:
- `apply(command)`: apply an actuation command to the actuator
- `get_feedback()`: read the current actuator feedback (e.g. speed, position)
- `detect_port()`: utility method to detect available actuator ports
- Managing actuator lifecycle (initialization, shutdown)

### Factory function
- `get_actuator()`: Constructs a new actuator instance based on runtime
configuration

## Usage example

```python
import goggles as gg
from flowgames.actuation import get_actuator_config_from_dict, get_actuator

# Configure actuator system
cfg_dict = gg.load_configuration("path/to/config.yaml")
config = get_actuator_config_from_dict(cfg_dict)

# Get actuator instance (hardware or simulation based on settings)
actuator = get_actuator(config)

# Control actuators using the apply method
actuator.apply({0: 0.1, 1: 0.2, 2: 0.3})  # Set speeds for 3 actuators

# Read current feedback using the get_feedback method
current_feedback = actuator.get_feedback()
```

## Configuration

Actuator behavior is determined by:
- `RUN_ON_HARDWARE` setting:
    Switches between hardware and simulation implementations
- YAML configuration files:
    Define port settings, limits, and operational parameters

## Thread safety

Each `get_actuator()` call constructs a new actuator instance; the module
keeps no shared state. External synchronization may be required if a single
actuator instance is shared across threads.
"""

import importlib
import math
from abc import abstractmethod
from dataclasses import dataclass, fields
from typing import Literal

import goggles as gg
import numpy as np

from flowgames.component import Component
from flowgames.logging import (
    get_loggers,
)
from flowgames.settings import RUN_ON_HARDWARE

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None

ActuationMode = Literal["speed", "current", "position"]
ActuatorModelName = Literal["Apisqueen", "Maxon", "MyActuator"]

# Command sent to an actuator: motor ID -> normalized value in [-1, 1].
# How motor IDs are interpreted is actuator-specific (CAN ID, position index,
# node ID, ...).  An empty dict is valid and produces no output.
ActuationCommand = dict[int, float]


@dataclass(frozen=True)
class ActuatorModel:
    """Information about an actuator model."""

    class_name: str
    config_class_name: str


ACTUATOR_MODELS: dict[ActuatorModelName, ActuatorModel] = {
    "Apisqueen": ActuatorModel(
        class_name="ActuatorApisqueen",
        config_class_name="ActuatorConfigApisqueen",
    ),
    "Maxon": ActuatorModel(
        class_name="ActuatorMaxon",
        config_class_name="ActuatorConfigMaxon",
    ),
    "MyActuator": ActuatorModel(
        class_name="ActuatorMyActuator",
        config_class_name="ActuatorConfigMyActuator",
    ),
}

SIM_ACTUATOR_MODELS: dict[ActuatorModelName, ActuatorModel] = {
    "Apisqueen": ActuatorModel(
        class_name="ActuatorSimApisqueen",
        config_class_name="ActuatorConfigApisqueen",
    ),
    "Maxon": ActuatorModel(
        class_name="ActuatorSimMaxon",
        config_class_name="ActuatorConfigMaxon",
    ),
    "MyActuator": ActuatorModel(
        class_name="ActuatorSimMyActuator",
        config_class_name="ActuatorConfigMyActuator",
    ),
}


@dataclass(frozen=True)
class ActuatorConfig(gg.PrettyConfig):
    """Configuration for the Actuator."""

    name: str = "flowgames.actuation"
    info_topic: str = (
        "system.info"  # topic to publish actuator state (e.g. "ready")
    )
    sim_publish_topic: str = (
        "actuator.command"  # topic for sim to publish applied commands
    )
    actuation_mode: ActuationMode = "speed"
    actuator_model: ActuatorModelName = "Apisqueen"
    max_attempts: int = 10
    first_episode_number: int = 0

    def __post_init__(self) -> None:
        """Validates the configuration parameters."""
        if self.actuator_model not in ACTUATOR_MODELS:
            raise ValueError(
                f"Unsupported actuator model: {self.actuator_model}. "
                f"Supported models are: {list(ACTUATOR_MODELS.keys())}"
            )
        if not isinstance(self.info_topic, str) or len(self.info_topic) == 0:
            raise ValueError("info_topic must be a non-empty string.")
        if (
            not isinstance(self.sim_publish_topic, str)
            or not self.sim_publish_topic
        ):
            raise ValueError("sim_publish_topic must be a non-empty string.")
        if self.actuation_mode not in ("speed", "current", "position"):
            raise ValueError(
                f"Unsupported actuation mode: {self.actuation_mode}. "
                f"Supported modes are: ['speed', 'current', 'position']"
            )
        if not isinstance(self.max_attempts, int) or self.max_attempts <= 0:
            raise ValueError("max_attempts must be a positive integer.")
        if not isinstance(self.name, str) or len(self.name) == 0:
            raise ValueError("name must be a non-empty string.")
        if (
            not isinstance(self.first_episode_number, int)
            or self.first_episode_number < 0
        ):
            raise ValueError(
                "first_episode_number must be a non-negative integer."
            )


class Actuator(Component):
    """A class to control the actuators."""

    hw: bool = RUN_ON_HARDWARE

    def __init__(self, config: ActuatorConfig) -> None:
        """Initializes the Actuator class.

        Args:
            config: The configuration for the actuator.
        """
        self.set_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in Actuator __init__"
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
        summary_logger.info(
            f"Initialization completed for actuator: {self.config.name}, with params {self.config}."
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
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in Actuator apply"
        episodic_logger.debug(f"Sending actuation command: {command}")
        if any(not math.isfinite(v) or abs(v) > 1.0 for v in command.values()):
            raise ValueError(
                f"Command {command} is not within the valid range "
                "[-1.0, 1.0] (NaN/inf are rejected)."
            )
        return self._apply_command(command, wait=wait)

    def get_feedback(self) -> np.ndarray:
        """Get the feedback of the actuators.

        Returns:
            np.ndarray: The feedback of the actuators.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in Actuator get_feedback"
        try:
            self._feedback = self._get_feedback()
        except Exception as e:
            episodic_logger.warning(
                f"Failed to get actuation values: {e}, node '{self.config.name}'"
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
        global summary_logger, episodic_logger
        _summary_logger, _episodic_logger = get_loggers()
        if _summary_logger is not None and _episodic_logger is not None:
            summary_logger = _summary_logger
            episodic_logger = _episodic_logger
        else:
            summary_logger = gg.get_logger(
                "flowgames.actuation.actuator",
                scope="flowgames.actuation.actuator",
                with_metrics=True,
            )
            episodic_logger = summary_logger
        self._set_loggers()

    def get_loggers(
        self,
    ) -> tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
        """Get the loggers for the actuator.

        Returns:
            tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
                The summary and episodic loggers.
        """
        return summary_logger, episodic_logger


# Keys consumed by the actuator *launcher* (not the config dataclass).
# They legitimately appear in the same YAML block, so they must not be
# flagged as unknown/typo'd keys.
_LAUNCHER_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "publish_feedback",
        "log_feedback",
        "sampling_hz",
        "run_start_time",
        "sim_publish_delay_min_s",
        "sim_publish_delay_max_s",
        # Device auto-detection, consumed by the launcher (not the config).
        "detect_port",
        "detect_channel",
    }
)


def get_actuator_config_from_dict(config_dict: dict) -> ActuatorConfig:
    """Load the actuator configuration from a dictionary.

    Unknown keys (typos, or stale flat-config names that do not exist on
    the resolved concrete config) are silently dropped by
    ``PrettyConfig.from_config``; this would let e.g.
    ``max_actuaton_current`` load with the default and misbehave on the
    bench. We log a clear warning for any key that is neither a field of
    the concrete config class nor a known launcher-level key.

    Args:
        config_dict: The dictionary containing the actuator configuration.

    Returns:
        ActuatorConfig: The loaded actuator configuration.
    """
    base_actuator_config = ActuatorConfig.from_config(config_dict)
    actuator_model_info = ACTUATOR_MODELS[base_actuator_config.actuator_model]
    module = importlib.import_module("flowgames.actuation.hw")
    ActuatorConfigClass = getattr(module, actuator_model_info.config_class_name)
    actuator_config = ActuatorConfigClass.from_config(config_dict)
    assert (
        actuator_config is not None
    ), "Failed to load actuator configuration from dict."

    declared = {f.name for f in fields(ActuatorConfigClass)}
    unknown = set(config_dict) - declared - _LAUNCHER_LEVEL_KEYS
    if unknown:
        gg.get_logger(
            "flowgames.actuation.actuator",
            scope="flowgames.actuation.actuator",
        ).warning(
            f"Ignoring unrecognized actuator config key(s) for "
            f"{base_actuator_config.actuator_model}: {sorted(unknown)}. "
            "These are silently dropped (likely a typo or a stale "
            f"flat-config name). Known fields: {sorted(declared)}."
        )
    return actuator_config


def get_actuator(actuator_config: ActuatorConfig) -> Actuator:
    """Constructs a new actuator instance for the given config.

    Args:
        actuator_config:
            The configuration for the actuator.

    Returns:
        Actuator: A newly constructed actuator instance.
    """
    if RUN_ON_HARDWARE:
        actuator_model = ACTUATOR_MODELS[actuator_config.actuator_model]
        actuator_module = importlib.import_module("flowgames.actuation.hw")
        ActuatorClass = getattr(actuator_module, actuator_model.class_name)
        actuator = ActuatorClass(actuator_config)
        assert actuator is not None, (
            "Failed to initialize actuator of "
            f"type {actuator_config.actuator_model} "
            f"with config {actuator_config}."
        )
        assert (
            summary_logger is not None
        ), "summary_logger is None in get_actuator"

        summary_logger.debug(
            f"Running on hardware: using {actuator_config.actuator_model}."
        )
    else:
        # Select the appropriate simulation class based on actuator model
        if actuator_config.actuator_model in SIM_ACTUATOR_MODELS:
            sim_model = SIM_ACTUATOR_MODELS[actuator_config.actuator_model]
            sim_module = importlib.import_module("flowgames.actuation.sim")
            ActuatorClass = getattr(sim_module, sim_model.class_name)
            actuator = ActuatorClass(actuator_config)
        else:
            # Fallback to generic simulation
            from flowgames.actuation.sim.ideal import ActuatorSim

            actuator = ActuatorSim(actuator_config)
        assert (
            summary_logger is not None
        ), "summary_logger is None in get_actuator"

        summary_logger.debug(
            f"Running in simulation: using simulation for {actuator_config.actuator_model}."
        )
    return actuator  # type: ignore

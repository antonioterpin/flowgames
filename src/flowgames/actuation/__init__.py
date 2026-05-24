"""Actuation package.

This package contains modules related to the actuation system of FlowGames,
including the actuation controller and publisher.
"""

from .actuator import (
    ActuationCommand,
    ActuationMode,
    Actuator,
    ActuatorConfig,
    get_actuator,
    get_actuator_config_from_dict,
)
from .actuator_launcher import launch_actuator
from .hw import (
    ActuatorConfigApisqueen,
    ActuatorConfigMaxon,
    ActuatorConfigMyActuator,
)

__all__ = [
    "Actuator",
    "ActuatorConfig",
    "ActuatorConfigApisqueen",
    "ActuatorConfigMaxon",
    "ActuatorConfigMyActuator",
    # Command/mode aliases are part of the public actuation contract.
    "ActuationCommand",
    "ActuationMode",
    "get_actuator",
    "get_actuator_config_from_dict",
    "launch_actuator",
]

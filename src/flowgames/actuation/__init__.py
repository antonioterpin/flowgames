"""Actuation package.

This package contains modules related to the actuation system of FlowGames,
including the actuation controller and publisher.
"""

from flowgames.actuation.apisqueen.config import ActuatorConfigApisqueen
from flowgames.actuation.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.maxon.config import ActuatorConfigMaxon
from flowgames.actuation.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.actuation.myactuator.config import ActuatorConfigMyActuator

from .actuator import (
    ActuationCommand,
    Actuator,
)
from .actuator_launcher import launch_actuator
from .config import ActuationMode, ActuatorConfig
from .factory import get_actuator, get_actuator_config_from_dict

__all__ = [
    # Command/mode aliases are part of the public actuation contract.
    "ActuationCommand",
    "ActuationMode",
    "Actuator",
    "ActuatorConfig",
    "ActuatorConfigApisqueen",
    "ActuatorConfigKstx06Plus",
    "ActuatorConfigMaxon",
    "ActuatorConfigMultiElementWing",
    "ActuatorConfigMyActuator",
    "get_actuator",
    "get_actuator_config_from_dict",
    "launch_actuator",
]

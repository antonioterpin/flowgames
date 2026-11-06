"""Actuator model names and backend class registrations."""

from dataclasses import dataclass, replace
from typing import Literal

ActuatorModelName = Literal[
    "Apisqueen", "KSTX06plus", "Maxon", "MultiElementWing", "MyActuator"
]


@dataclass(frozen=True)
class ActuatorModel:
    """Information about an actuator model."""

    class_name: str
    config_class_name: str
    sim_class_name: str | None = None


ACTUATOR_MODELS: dict[ActuatorModelName, ActuatorModel] = {
    "Apisqueen": ActuatorModel(
        class_name="ActuatorApisqueen",
        config_class_name="ActuatorConfigApisqueen",
        sim_class_name="ActuatorSimApisqueen",
    ),
    "KSTX06plus": ActuatorModel(
        class_name="ActuatorKstx06Plus",
        config_class_name="ActuatorConfigKstx06Plus",
        sim_class_name="ActuatorSimKstx06Plus",
    ),
    "Maxon": ActuatorModel(
        class_name="ActuatorMaxon",
        config_class_name="ActuatorConfigMaxon",
        sim_class_name="ActuatorSimMaxon",
    ),
    "MultiElementWing": ActuatorModel(
        class_name="ActuatorMultiElementWing",
        config_class_name="ActuatorConfigMultiElementWing",
    ),
    "MyActuator": ActuatorModel(
        class_name="ActuatorMyActuator",
        config_class_name="ActuatorConfigMyActuator",
        sim_class_name="ActuatorSimMyActuator",
    ),
}

SIM_ACTUATOR_MODELS: dict[ActuatorModelName, ActuatorModel] = {
    name: replace(model, class_name=model.sim_class_name)
    for name, model in ACTUATOR_MODELS.items()
    if model.sim_class_name is not None
}

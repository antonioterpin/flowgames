"""TinyROS topology for vision-pipeline scaling setup-v0."""

from __future__ import annotations

import os
from typing import Any

from tinyros import TinyNetworkConfig

ENV_PORT_ENV = "FLOWGAMES_ENVIRONMENT_PORT"
PROP_PORT_ENV = "FLOWGAMES_PROPULSION_CONTROLLER_PORT"
MOTOR_PORT_ENV = "FLOWGAMES_CYLINDER_CONTROLLER_PORT"
VISION_PORT_ENV = "FLOWGAMES_VISION_PORT"
TORQUE_PORT_ENV = "FLOWGAMES_TORQUE_PORT"


class Nodes:
    """Process node names."""

    ENV = "environment"
    PROP = "propellers"
    MOTOR = "cylinder"
    TORQUE = "torque"
    VISION = "vision"


class Topics:
    """Topics transported through the experiment."""

    PROP_CMD = "propellers.command"
    MOTOR_CMD = "cylinder.command"
    TORQUE_CMD = "torque.command"
    VISION_CMD = "vision.command"
    PROP_ACTION = "propellers.commanded_speed"
    MOTOR_ACTION = "cylinder.commanded_speed"
    MOTOR_SPEED = "cylinder.speed"
    TORQUE_FILTERED = "torque.filtered"
    IMAGES = "vision.images"
    FLOW = "vision.flow"
    INFO = "system.info"


_NETWORK_CONFIG: dict[str, dict[str, dict[str, Any]]] = {
    "nodes": {
        Nodes.ENV: {
            "port": int(os.getenv(ENV_PORT_ENV, "6000")),
            "host": "localhost",
        },
        Nodes.PROP: {
            "port": int(os.getenv(PROP_PORT_ENV, "6001")),
            "host": "localhost",
        },
        Nodes.MOTOR: {
            "port": int(os.getenv(MOTOR_PORT_ENV, "6002")),
            "host": "localhost",
        },
        Nodes.VISION: {
            "port": int(os.getenv(VISION_PORT_ENV, "6003")),
            "host": "localhost",
        },
        Nodes.TORQUE: {
            "port": int(os.getenv(TORQUE_PORT_ENV, "6004")),
            "host": "localhost",
        },
    },
    "connections": {
        Nodes.ENV: {
            Topics.PROP_CMD: [{"actor": Nodes.PROP, "cb_name": "on_cmd"}],
            Topics.MOTOR_CMD: [{"actor": Nodes.MOTOR, "cb_name": "on_cmd"}],
            Topics.TORQUE_CMD: [{"actor": Nodes.TORQUE, "cb_name": "on_cmd"}],
            Topics.VISION_CMD: [{"actor": Nodes.VISION, "cb_name": "on_cmd"}],
            Topics.PROP_ACTION: [
                {"actor": Nodes.PROP, "cb_name": "on_actuation_command"}
            ],
            Topics.MOTOR_ACTION: [
                {"actor": Nodes.MOTOR, "cb_name": "on_actuation_command"}
            ],
        },
        Nodes.PROP: {
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.MOTOR: {
            Topics.MOTOR_SPEED: [
                {"actor": Nodes.ENV, "cb_name": "on_cylinder_speed"}
            ],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.TORQUE: {
            Topics.TORQUE_FILTERED: [
                {"actor": Nodes.ENV, "cb_name": "on_torque_filtered"}
            ],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.VISION: {
            Topics.IMAGES: [{"actor": Nodes.ENV, "cb_name": "on_images"}],
            Topics.FLOW: [{"actor": Nodes.ENV, "cb_name": "on_flow"}],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

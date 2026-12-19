"""Network configuration for flow tracking.

The cylinders and propellers share a MyActuator CAN node. Their installed
IDs come from this experiment's cylinder and propeller configuration.
"""

import os
from copy import deepcopy
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the flow-tracking experiment."""

    ENV = "environment"
    MOTORS = "motors"
    VISION = "vision"
    FILTER = "filter_bank"


class Topics:
    """Topic names used in the flow-tracking experiment."""

    MOTORS_CMD = "motors.command"
    VISION_CMD = "vision.command"
    FILTER_CMD = "filter_bank.command"

    MOTOR_ACTION = "motors.commanded_speed"
    PREVIOUS_ACTION = "agent.previous_action"

    MOTOR_SPEED = "motors.speed"
    TORQUE_FILTERED = "torque.filtered"  # Unused shared-builder option.
    VISION_FLOW = "vision.flow"
    VISION_FLOW_REFERENCE = "vision.flow_reference"
    VISION_IMAGES = "vision.images"

    INFO = "system.info"


_NETWORK_CONFIG: dict[str, dict[str, dict[str, Any]]] = {
    "nodes": {
        Nodes.ENV: {
            "port": int(os.getenv("FLOWGAMES_ENVIRONMENT_PORT", "6000")),
            "host": "localhost",
        },
        Nodes.MOTORS: {
            "port": int(os.getenv("FLOWGAMES_MOTORS_PORT", "6001")),
            "host": "localhost",
        },
        Nodes.VISION: {
            "port": int(os.getenv("FLOWGAMES_VISION_PORT", "6003")),
            "host": "localhost",
        },
        Nodes.FILTER: {
            "port": int(os.getenv("FLOWGAMES_FILTER_BANK_PORT", "6005")),
            "host": "localhost",
        },
    },
    "connections": {
        Nodes.ENV: {
            Topics.MOTORS_CMD: [
                {"actor": Nodes.MOTORS, "cb_name": "on_cmd"},
            ],
            Topics.VISION_CMD: [
                {"actor": Nodes.VISION, "cb_name": "on_cmd"},
            ],
            Topics.FILTER_CMD: [
                {"actor": Nodes.FILTER, "cb_name": "on_cmd"},
            ],
            Topics.MOTOR_ACTION: [
                {"actor": Nodes.MOTORS, "cb_name": "on_actuation_command"},
                {"actor": Nodes.FILTER, "cb_name": "on_input"},
            ],
        },
        Nodes.MOTORS: {
            Topics.MOTOR_SPEED: [
                {"actor": Nodes.ENV, "cb_name": "on_cylinder_speed"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.VISION: {
            # No in-graph consumer, but the vision node validates every
            # configured stream topic against its publisher list, and
            # enabling vision.publish.image must not require a network
            # change.
            Topics.VISION_IMAGES: [],
            Topics.VISION_FLOW_REFERENCE: [
                {"actor": Nodes.ENV, "cb_name": "on_vision_flow_reference"},
            ],
            Topics.VISION_FLOW: [
                {"actor": Nodes.ENV, "cb_name": "on_vision_flow"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.FILTER: {
            Topics.PREVIOUS_ACTION: [
                {"actor": Nodes.ENV, "cb_name": "on_agent_previous_action"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)


def build_network_config(include_previous_action: bool) -> TinyNetworkConfig:
    """Omit the previous-action relay and its connections when disabled."""
    if include_previous_action:
        return NETWORK_CONFIG
    config = deepcopy(_NETWORK_CONFIG)
    config["nodes"].pop(Nodes.FILTER)
    config["connections"].pop(Nodes.FILTER)
    environment = config["connections"][Nodes.ENV]
    environment.pop(Topics.FILTER_CMD)
    environment[Topics.MOTOR_ACTION] = [
        subscription
        for subscription in environment[Topics.MOTOR_ACTION]
        if subscription["actor"] != Nodes.FILTER
    ]
    return TinyNetworkConfig.load_from_config(config=config)

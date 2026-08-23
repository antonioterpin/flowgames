"""Network configuration for drag_control (setup_v0).

Setup v0 uses serial-bus hardware: 3 Apisqueen propellers on one node
(:attr:`Nodes.PROP`) and a single Maxon EPOS2 cylinder motor on another
(:attr:`Nodes.MOTOR`). Unlike setup_v1's unified CAN layer, these are
two separate actuator processes.
"""

import os
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the drag control experiment."""

    ENV = "environment"
    PROP = "propellers"
    MOTOR = "cylinder"
    VISION = "vision"
    TORQUE = "torque"
    FILTER = "filter_bank"


class Topics:
    """Topic names used in the drag control experiment."""

    PROP_CMD = "propellers.command"
    MOTOR_CMD = "cylinder.command"
    TORQUE_CMD = "torque.command"
    VISION_CMD = "vision.command"
    FILTER_CMD = "filter_bank.command"

    PROP_ACTION = "propellers.speeds_command"
    MOTOR_ACTION = "cylinder.speed_command"

    PREVIOUS_ACTION = "agent.previous_action"

    MOTOR_SPEED = "cylinder.speed"
    TORQUE_FILTERED = "torque.filtered"
    VISION_FLOW = "vision.flow"
    VISION_IMAGES = "vision.images"

    INFO = "system.info"


_NETWORK_CONFIG: dict[str, dict[str, dict[str, Any]]] = {
    "nodes": {
        Nodes.ENV: {
            "port": int(os.getenv("FLOWGAMES_ENVIRONMENT_PORT", "6000")),
            "host": "localhost",
        },
        Nodes.PROP: {
            "port": int(
                os.getenv("FLOWGAMES_PROPULSION_CONTROLLER_PORT", "6001")
            ),
            "host": "localhost",
        },
        Nodes.MOTOR: {
            "port": int(
                os.getenv("FLOWGAMES_CYLINDER_CONTROLLER_PORT", "6002")
            ),
            "host": "localhost",
        },
        Nodes.VISION: {
            "port": int(os.getenv("FLOWGAMES_VISION_PORT", "6003")),
            "host": "localhost",
        },
        Nodes.TORQUE: {
            "port": int(os.getenv("FLOWGAMES_TORQUE_PORT", "6004")),
            "host": "localhost",
        },
        Nodes.FILTER: {
            "port": int(os.getenv("FLOWGAMES_FILTER_BANK_PORT", "6005")),
            "host": "localhost",
        },
    },
    "connections": {
        Nodes.ENV: {
            Topics.PROP_CMD: [
                {"actor": Nodes.PROP, "cb_name": "on_cmd"},
            ],
            Topics.MOTOR_CMD: [
                {"actor": Nodes.MOTOR, "cb_name": "on_cmd"},
            ],
            Topics.TORQUE_CMD: [
                {"actor": Nodes.TORQUE, "cb_name": "on_cmd"},
            ],
            Topics.VISION_CMD: [
                {"actor": Nodes.VISION, "cb_name": "on_cmd"},
            ],
            Topics.FILTER_CMD: [
                {"actor": Nodes.FILTER, "cb_name": "on_cmd"},
            ],
            Topics.PROP_ACTION: [
                {"actor": Nodes.PROP, "cb_name": "on_actuation_command"},
            ],
            Topics.MOTOR_ACTION: [
                {"actor": Nodes.MOTOR, "cb_name": "on_actuation_command"},
                {"actor": Nodes.FILTER, "cb_name": "on_input"},
            ],
        },
        Nodes.PROP: {
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.MOTOR: {
            Topics.MOTOR_SPEED: [
                {"actor": Nodes.ENV, "cb_name": "on_cylinder_speed"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.TORQUE: {
            Topics.TORQUE_FILTERED: [
                {"actor": Nodes.ENV, "cb_name": "on_torque_filtered"},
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

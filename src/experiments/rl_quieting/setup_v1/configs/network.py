"""Network configuration for rl_quieting (setup_v1).

The drag_control setup-v1 hardware (MyActuator cylinders and propellers on
one CAN node, the camera, the torque sensor). The vision node's flow on
``vision.flow`` feeds both the agent's observation and the reward. The
torque node is wired but only launched when the agent observes torque.
"""

import os
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the rl_quieting experiment."""

    ENV = "environment"
    MOTORS = "motors"
    VISION = "vision"
    TORQUE = "torque"
    FILTER = "filter_bank"


class Topics:
    """Topic names used in the rl_quieting experiment."""

    MOTORS_CMD = "motors.command"
    TORQUE_CMD = "torque.command"
    VISION_CMD = "vision.command"
    FILTER_CMD = "filter_bank.command"

    MOTOR_ACTION = "motors.commanded_speed"
    PREVIOUS_ACTION = "agent.previous_action"

    MOTOR_SPEED = "motors.speed"
    TORQUE_FILTERED = "torque.filtered"
    VISION_FLOW = "vision.flow"
    VISION_IMAGES = "vision.images"

    INFO = "system.info"


# The agent's observations by config name (``agent.observations``).
OBSERVATIONS: dict[str, str] = {
    "flow": Topics.VISION_FLOW,
    "torque": Topics.TORQUE_FILTERED,
    "motor_speed": Topics.MOTOR_SPEED,
    "previous_action": Topics.PREVIOUS_ACTION,
}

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
            Topics.MOTORS_CMD: [
                {"actor": Nodes.MOTORS, "cb_name": "on_cmd"},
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
        Nodes.TORQUE: {
            Topics.TORQUE_FILTERED: [
                {"actor": Nodes.ENV, "cb_name": "on_torque_filtered"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.VISION: {
            # The viewer shows the pair through the environment; the
            # vision node only publishes it when the viewer is on.
            Topics.VISION_IMAGES: [
                {"actor": Nodes.ENV, "cb_name": "on_vision_images"},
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

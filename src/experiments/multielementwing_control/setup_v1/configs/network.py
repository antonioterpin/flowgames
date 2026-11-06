"""Network configuration for multielementwing_control (setup_v1).

The multielementwing node takes the agent's pose commands and publishes
its feedback to the filter bank, which selects the observation, and to
the environment, which computes the reward. The propeller node holds the
flow and takes commands only from the reset.
"""

import os
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the multielementwing control experiment."""

    ENV = "environment"
    MULTIELEMENTWING = "multielementwing"
    MOTORS = "motors"
    FILTER = "filter_bank"
    VISION = "vision"


class Topics:
    """Topic names used in the multielementwing control experiment."""

    MULTIELEMENTWING_CMD = "multielementwing.command"
    MOTORS_CMD = "motors.command"
    FILTER_CMD = "filter_bank.command"
    VISION_CMD = "vision.command"
    VISION_FLOW = "vision.flow"
    VISION_IMAGES = "vision.images"

    ACTION = "multielementwing.commanded_pose"

    FEEDBACK = "multielementwing.feedback"
    OBSERVATION = "multielementwing.observation"
    MOTOR_SPEED = "motors.speed"

    INFO = "system.info"


_NETWORK_CONFIG: dict[str, dict[str, dict[str, Any]]] = {
    "nodes": {
        Nodes.ENV: {
            "port": int(os.getenv("FLOWGAMES_ENVIRONMENT_PORT", "0")),
            "host": "localhost",
        },
        Nodes.MOTORS: {
            "port": int(os.getenv("FLOWGAMES_MOTORS_PORT", "0")),
            "host": "localhost",
        },
        Nodes.VISION: {
            "port": int(os.getenv("FLOWGAMES_VISION_PORT", "0")),
            "host": "localhost",
        },
        Nodes.FILTER: {
            "port": int(os.getenv("FLOWGAMES_FILTER_BANK_PORT", "0")),
            "host": "localhost",
        },
        Nodes.MULTIELEMENTWING: {
            "port": int(os.getenv("FLOWGAMES_MULTIELEMENTWING_PORT", "0")),
            "host": "localhost",
        },
    },
    "connections": {
        Nodes.ENV: {
            Topics.MULTIELEMENTWING_CMD: [
                {"actor": Nodes.MULTIELEMENTWING, "cb_name": "on_cmd"},
            ],
            Topics.MOTORS_CMD: [
                {"actor": Nodes.MOTORS, "cb_name": "on_cmd"},
            ],
            Topics.FILTER_CMD: [
                {"actor": Nodes.FILTER, "cb_name": "on_cmd"},
            ],
            Topics.VISION_CMD: [
                {"actor": Nodes.VISION, "cb_name": "on_cmd"},
            ],
            Topics.ACTION: [
                {
                    "actor": Nodes.MULTIELEMENTWING,
                    "cb_name": "on_actuation_command",
                },
            ],
        },
        Nodes.MULTIELEMENTWING: {
            Topics.FEEDBACK: [
                {"actor": Nodes.FILTER, "cb_name": "on_input"},
                {"actor": Nodes.ENV, "cb_name": "on_multielementwing_feedback"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.MOTORS: {
            Topics.MOTOR_SPEED: [
                {"actor": Nodes.ENV, "cb_name": "on_motor_speed"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.VISION: {
            Topics.VISION_FLOW: [
                {"actor": Nodes.ENV, "cb_name": "on_vision_flow"},
            ],
            Topics.VISION_IMAGES: [
                {"actor": Nodes.ENV, "cb_name": "on_vision_images"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.FILTER: {
            Topics.OBSERVATION: [
                {"actor": Nodes.ENV, "cb_name": "on_observation"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

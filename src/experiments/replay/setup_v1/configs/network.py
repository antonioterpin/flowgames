"""Network configuration for the replay experiment (setup_v1).

Setup v1 uses MyActuator CAN motors on a single bus managed by one
actuator node. The replay experiment keeps the torque sensor wired up
for observability but does not use it in a reward.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the replay experiment."""

    ENV = "environment"
    MOTORS = "motors"
    TORQUE = "torque"


class Topics:
    """Topic names used in the replay experiment."""

    MOTOR_ACTION = "motors.commanded_speed"

    MOTOR_SPEED = "motors.speed"
    TORQUE_FILTERED = "torque.filtered"

    MOTORS_CMD = "motors.command"
    TORQUE_CMD = "torque.command"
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
        Nodes.TORQUE: {
            "port": int(os.getenv("FLOWGAMES_TORQUE_PORT", "6003")),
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
            Topics.MOTOR_ACTION: [
                {"actor": Nodes.MOTORS, "cb_name": "on_actuation_command"},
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
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

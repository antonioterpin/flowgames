"""Network configuration for open_loop_optimization (setup_v1).

Setup v1 uses MyActuator motors 19, 20 (propellers) and 1 (cylinder)
on a single CAN bus. All motors are managed by one actuator node to avoid
CAN channel conflicts.
"""

import os
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the experiment."""

    ENV = "environment"
    MOTORS = "motors"  # Single CAN node for MyActuator motors 19, 20, 1
    TORQUE = "torque"


class Topics:
    """Topics used in the experiment."""

    # Agent action (env routes agent commands here)
    MOTOR_ACTION = "motors.commanded_speed"

    # Measurements (env subscribes to these)
    MOTOR_SPEED = "motors.speed"
    TORQUE_FILTERED = "torque.filtered"

    # Simulated-time ticks pacing the agents' observation-action loop.
    # Produced by the environment itself, so it appears in no connection
    # below.
    CLOCK = "environment.clock"

    # System commands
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
                {
                    "actor": Nodes.MOTORS,
                    "cb_name": "on_cmd",
                }
            ],
            Topics.TORQUE_CMD: [
                {
                    "actor": Nodes.TORQUE,
                    "cb_name": "on_cmd",
                },
            ],
            Topics.MOTOR_ACTION: [
                {"actor": Nodes.MOTORS, "cb_name": "on_actuation_command"},
            ],
        },
        Nodes.TORQUE: {
            Topics.TORQUE_FILTERED: [
                {
                    "actor": Nodes.ENV,
                    "cb_name": "on_torque_filtered",
                }
            ],
            Topics.INFO: [
                {
                    "actor": Nodes.ENV,
                    "cb_name": "on_info",
                }
            ],
        },
        Nodes.MOTORS: {
            Topics.MOTOR_SPEED: [
                {
                    "actor": Nodes.ENV,
                    "cb_name": "on_cylinder_speed",
                }
            ],
            Topics.INFO: [
                {
                    "actor": Nodes.ENV,
                    "cb_name": "on_info",
                }
            ],
        },
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

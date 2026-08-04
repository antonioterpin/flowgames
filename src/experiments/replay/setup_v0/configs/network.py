"""Network configuration for the replay experiment (setup_v0).

Setup v0 has fixed serial-bus hardware: 3 Apisqueen propellers on one
node (:attr:`Nodes.PROP`) and a single Maxon EPOS2 cylinder motor on
another (:attr:`Nodes.MOTOR`). The replay experiment keeps the torque
sensor wired up for observability but does not use it in a reward.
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
    PROP = "propellers"
    MOTOR = "cylinder"
    TORQUE = "torque"


class Topics:
    """Topic names used in the replay experiment."""

    PROP_CMD = "propellers.command"
    MOTOR_CMD = "cylinder.command"
    TORQUE_CMD = "torque.command"

    PROP_ACTION = "propellers.commanded_speed"
    MOTOR_ACTION = "cylinder.commanded_speed"

    MOTOR_SPEED = "cylinder.speed"
    TORQUE_FILTERED = "torque.filtered"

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
        Nodes.TORQUE: {
            "port": int(os.getenv("FLOWGAMES_TORQUE_PORT", "6004")),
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
            Topics.PROP_ACTION: [
                {"actor": Nodes.PROP, "cb_name": "on_actuation_command"},
            ],
            Topics.MOTOR_ACTION: [
                {"actor": Nodes.MOTOR, "cb_name": "on_actuation_command"},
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
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

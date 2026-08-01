"""Network configuration for open_loop_optimization (setup_v0).

Two actuator nodes on serial hardware:

- :attr:`Nodes.PROP`--3 Apisqueen propellers on ``/dev/ttyACM0``.
- :attr:`Nodes.MOTOR`--Maxon EPOS2 cylinder motor on ``/dev/ttyUSB0``.

A team may run a sine agent on either (or both), hence both action
topics are always wired up; unused ones simply receive no commands.
"""

import os
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()

# Env var names for each node's TinyROS port. The solver evaluator sets each to
# a fresh free port per trial so back-to-back trials never collide on a shared
# port (a fixed port lingers in TIME_WAIT after the trial subprocess exits).
ENV_PORT_ENV = "FLOWGAMES_ENVIRONMENT_PORT"
PROP_PORT_ENV = "FLOWGAMES_PROPULSION_CONTROLLER_PORT"
MOTOR_PORT_ENV = "FLOWGAMES_CYLINDER_CONTROLLER_PORT"
TORQUE_PORT_ENV = "FLOWGAMES_TORQUE_PORT"


class Nodes:
    """Node names used in the open_loop_optimization experiment."""

    ENV = "environment"
    PROP = "propellers"
    MOTOR = "cylinder"
    TORQUE = "torque"


class Topics:
    """Topic names used in the open_loop_optimization experiment."""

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
        Nodes.TORQUE: {
            "port": int(os.getenv(TORQUE_PORT_ENV, "6004")),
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

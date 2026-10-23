"""Network configuration for foil_control (setup_v1).

Three nodes: the environment, the KSTX06plus foil's 7 joints and the load
cell under it. The environment sends the foil its joint targets and both
devices their commands; the foil sends back its joint angles, the load
cell its lift and drag. In simulation the two devices meet only in the
water channel: the foil pushes its shape under its node name, the law
turns it into forces, and the load cell reads them.
"""

import os
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the foil control experiment."""

    ENV = "environment"
    FOIL = "foil"
    LOADCELL = "loadcell"


class Topics:
    """Topic names used in the foil control experiment."""

    FOIL_CMD = "foil.command"
    LOADCELL_CMD = "loadcell.command"

    FOIL_TARGET_ANGLES = "foil.target_angles"

    FOIL_JOINT_ANGLES = "foil.joint_angles"
    LOADCELL_FORCES = "loadcell.forces"

    INFO = "system.info"


_NETWORK_CONFIG: dict[str, dict[str, dict[str, Any]]] = {
    "nodes": {
        Nodes.ENV: {
            "port": int(os.getenv("FLOWGAMES_ENVIRONMENT_PORT", "6000")),
            "host": "localhost",
        },
        Nodes.FOIL: {
            "port": int(os.getenv("FLOWGAMES_FOIL_PORT", "6001")),
            "host": "localhost",
        },
        Nodes.LOADCELL: {
            "port": int(os.getenv("FLOWGAMES_LOADCELL_PORT", "6002")),
            "host": "localhost",
        },
    },
    "connections": {
        Nodes.ENV: {
            Topics.FOIL_CMD: [
                {"actor": Nodes.FOIL, "cb_name": "on_cmd"},
            ],
            Topics.LOADCELL_CMD: [
                {"actor": Nodes.LOADCELL, "cb_name": "on_cmd"},
            ],
            Topics.FOIL_TARGET_ANGLES: [
                {"actor": Nodes.FOIL, "cb_name": "on_actuation_command"},
            ],
        },
        Nodes.FOIL: {
            Topics.FOIL_JOINT_ANGLES: [
                {"actor": Nodes.ENV, "cb_name": "on_foil_joint_angles"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        Nodes.LOADCELL: {
            Topics.LOADCELL_FORCES: [
                {"actor": Nodes.ENV, "cb_name": "on_loadcell_forces"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

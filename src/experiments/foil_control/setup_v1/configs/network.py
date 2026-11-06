"""Network configuration for foil_control (setup_v1).

Core nodes: the environment, the KSTX06plus foil's 7 joints, the load
cell under it and the propellers that drive the flow. The environment
sends the foil its joint targets and every device its commands; the foil
sends back its joint angles, the load cell its lift and drag. The
propellers publish only their info: no one observes their speeds.
An optional vision node supplies camera-derived flow observations.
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
    PROPELLERS = "propellers"
    VISION = "vision"


class Topics:
    """Topic names used in the foil control experiment."""

    FOIL_CMD = "foil.command"
    LOADCELL_CMD = "loadcell.command"
    PROPELLERS_CMD = "propellers.command"
    VISION_CMD = "vision.command"
    VISION_FLOW = "vision.flow"
    VISION_IMAGES = "vision.images"

    FOIL_TARGET_ANGLES = "foil.target_angles"

    FOIL_JOINT_ANGLES = "foil.joint_angles"
    LOADCELL_FORCES = "loadcell.forces"

    INFO = "system.info"


_NETWORK_CONFIG: dict[str, dict[str, dict[str, Any]]] = {
    "nodes": {
        Nodes.ENV: {
            "port": int(os.getenv("FLOWGAMES_ENVIRONMENT_PORT", "0")),
            "host": "localhost",
        },
        Nodes.FOIL: {
            "port": int(os.getenv("FLOWGAMES_FOIL_PORT", "0")),
            "host": "localhost",
        },
        Nodes.LOADCELL: {
            "port": int(os.getenv("FLOWGAMES_LOADCELL_PORT", "0")),
            "host": "localhost",
        },
        Nodes.PROPELLERS: {
            "port": int(os.getenv("FLOWGAMES_PROPELLERS_PORT", "0")),
            "host": "localhost",
        },
        Nodes.VISION: {
            "port": int(os.getenv("FLOWGAMES_VISION_PORT", "0")),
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
            Topics.PROPELLERS_CMD: [
                {"actor": Nodes.PROPELLERS, "cb_name": "on_cmd"},
            ],
            Topics.VISION_CMD: [
                {"actor": Nodes.VISION, "cb_name": "on_cmd"},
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
        Nodes.PROPELLERS: {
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
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

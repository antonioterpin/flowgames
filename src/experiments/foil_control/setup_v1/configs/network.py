"""Node connections for the foil experiment."""

import os
from copy import deepcopy
from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names used in the foil control experiment."""

    ENV = "environment"
    FOIL = "foil"
    LOADCELL = "loadcell"
    FORCE_MEAN = "force_mean"
    PROPELLERS = "propellers"
    VISION = "vision"
    NETWORK_CAMERA = "network_camera"


class Topics:
    """Topic names used in the foil control experiment."""

    FOIL_CMD = "foil.command"
    LOADCELL_CMD = "loadcell.command"
    FORCE_MEAN_CMD = "force_mean.command"
    PROPELLERS_CMD = "propellers.command"
    VISION_CMD = "vision.command"
    VISION_FLOW = "vision.flow"
    VISION_IMAGES = "vision.images"
    NETWORK_CAMERA_CMD = "network_camera.command"

    FOIL_TARGET_ANGLES = "foil.target_angles"

    FOIL_JOINT_ANGLES = "foil.joint_angles"
    LOADCELL_FORCES = "loadcell.forces"
    FORCE_MEAN = "loadcell.force_mean"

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
        Nodes.FORCE_MEAN: {
            "port": int(os.getenv("FLOWGAMES_FORCE_MEAN_PORT", "0")),
            "host": "localhost",
        },
        Nodes.NETWORK_CAMERA: {
            "port": int(os.getenv("FLOWGAMES_NETWORK_CAMERA_PORT", "0")),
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
        Nodes.NETWORK_CAMERA: {
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.ENV: {
            Topics.NETWORK_CAMERA_CMD: [
                {"actor": Nodes.NETWORK_CAMERA, "cb_name": "on_cmd"}
            ],
            Topics.FOIL_CMD: [
                {"actor": Nodes.FOIL, "cb_name": "on_cmd"},
            ],
            Topics.LOADCELL_CMD: [
                {"actor": Nodes.LOADCELL, "cb_name": "on_cmd"},
            ],
            Topics.FORCE_MEAN_CMD: [
                {"actor": Nodes.FORCE_MEAN, "cb_name": "on_cmd"},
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
                {"actor": Nodes.FORCE_MEAN, "cb_name": "on_input"},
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
        Nodes.FORCE_MEAN: {
            Topics.FORCE_MEAN: [
                {"actor": Nodes.ENV, "cb_name": "on_force_mean"},
            ],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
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


def build_network_config(
    *,
    network_camera: bool = False,
    vision: bool = False,
    force_mean: bool = False,
) -> TinyNetworkConfig:
    """Build the foil network with independent vision and recording nodes.

    Args:
        network_camera: Enable the network recording camera.
        vision: Enable the PIV camera for flow observations.
        force_mean: Publish episode mean forces and sample count.

    Returns:
        Connections and configured endpoints for the enabled nodes.
    """
    config = deepcopy(_NETWORK_CONFIG)
    enabled = set(config["nodes"])
    if not network_camera:
        enabled.remove(Nodes.NETWORK_CAMERA)
    if not vision:
        enabled.remove(Nodes.VISION)
    if not force_mean:
        enabled.remove(Nodes.FORCE_MEAN)
    config["nodes"] = {n: c for n, c in config["nodes"].items() if n in enabled}
    config["connections"] = {
        node: {
            topic: [s for s in subscribers if s["actor"] in enabled]
            for topic, subscribers in topics.items()
            if any(s["actor"] in enabled for s in subscribers)
        }
        for node, topics in config["connections"].items()
        if node in enabled
    }
    return TinyNetworkConfig.load_from_config(config=config)


NETWORK_CONFIG = build_network_config(vision=True)

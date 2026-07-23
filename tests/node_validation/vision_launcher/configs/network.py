"""Network configuration for Vision Launcher Analysis.

Two-node setup:
  1. CommandNode: Receives vision outputs and sends control commands.
  2. VisionNode: Created by launch_camera, publishes images/flow/seeding
     density.
"""

from typing import Any

from dotenv import load_dotenv
from tinyros import TinyNetworkConfig

load_dotenv()


class Nodes:
    """Node names in the vision launcher network."""

    COMMANDER = "commander"
    VISION = "vision"


class Topics:
    """Topic names in the vision launcher network."""

    VISION_COMMAND = "/vision/command"
    VISION_IMAGES = "/vision/images"
    VISION_FLOW = "/vision/flow"
    VISION_SEEDING_DENSITY = "/vision/seeding_density"
    INFO = "/info"


_NETWORK_CONFIG: dict[str, dict[str, dict[str, Any]]] = {
    "nodes": {
        Nodes.COMMANDER: {
            "port": 9551,
            "host": "localhost",
        },
        Nodes.VISION: {
            "port": 9552,
            "host": "localhost",
        },
    },
    "connections": {
        Nodes.COMMANDER: {
            Topics.VISION_COMMAND: [
                {
                    "actor": Nodes.VISION,
                    "cb_name": "on_cmd",
                }
            ],
        },
        Nodes.VISION: {
            Topics.VISION_IMAGES: [
                {
                    "actor": Nodes.COMMANDER,
                    "cb_name": "on_vision_images",
                }
            ],
            Topics.VISION_FLOW: [
                {
                    "actor": Nodes.COMMANDER,
                    "cb_name": "on_vision_flow",
                }
            ],
            Topics.VISION_SEEDING_DENSITY: [
                {
                    "actor": Nodes.COMMANDER,
                    "cb_name": "on_vision_seeding_density",
                }
            ],
            Topics.INFO: [
                {
                    "actor": Nodes.COMMANDER,
                    "cb_name": "on_info",
                }
            ],
        },
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)

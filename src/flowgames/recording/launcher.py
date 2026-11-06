"""Launch an independent episode recorder."""

import time
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.logging import create_component_loggers, set_loggers
from flowgames.recording.config import RecordingConfig
from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.recording.node import RecordingNode


def launch_recording(
    config: dict[str, Any], _: Any, network_config: TinyNetworkConfig
) -> None:
    """Run snapshot or video capture with the shared component lifecycle."""
    summary, episodic = create_component_loggers(
        name=config["name"],
        first_episode_number=config["first_episode_number"],
        run_start_time=config.get("run_start_time"),
    )
    set_loggers(summary, episodic)
    node = None
    try:
        policy = RecordingConfig.from_config(config)
        NetworkRecordingConfig.from_config(policy.camera_config)
        node = RecordingNode(
            name=config["name"],
            command_topic=config["command_topic"],
            info_topic=config["info_topic"],
            first_episode_number=config["first_episode_number"],
            config=policy,
            network_config=network_config,
        )
        with gg.GracefulShutdown() as shutdown:
            if node.startup(lambda: shutdown.stop):
                node.ready()
                while not node.stopping and not shutdown.stop:
                    node.check_health()
                    time.sleep(0.05)
    except Exception as error:
        summary.error(f"Recording failed: {error}")
        if node is not None:
            node.fatal(str(error))
    finally:
        try:
            if node is not None:
                try:
                    node.stop()
                finally:
                    node.terminated()
        finally:
            gg.finish()

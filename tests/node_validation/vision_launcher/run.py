"""Vision Launcher Analysis - Validate camera node outputs and lifecycle.

This script drives a two-node setup:
  1. CommandNode: Monitors vision outputs and sends commands to camera node.
  2. VisionNode: Created by launch_camera, publishes images/flow/seeding
     density.

It exits non-zero when the camera node never reports ready, when any
monitored stream delivers fewer than ``--min-messages`` messages, or when
the worker process outlives its join timeout, so a run can gate a
release instead of only printing counts.

Example usage:
    >>> GOGGLES_SOCKET=/run/user/$UID/gg-7774.sock \
    ...     uv run python -m tests.node_validation.vision_launcher.run
    >>> GOGGLES_SOCKET=/run/user/$UID/gg-7774.sock \
    ...     uv run python -m tests.node_validation.vision_launcher.run \
    ...     --verbose --duration 60
"""

import argparse
import time
from pathlib import Path
from typing import Any

import goggles as gg
import portal
from tinyros import TinyNetworkConfig, TinyNode

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesCmd, FlowGamesInfo
from flowgames.logging import attach_console
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.utils import POLLING_TIME_S
from flowgames.vision.camera_launcher import launch_camera
from tests.hw_diagnostics._harness import attach_wandb, load_local_config
from tests.node_validation.vision_launcher.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)

logger = gg.get_logger(
    "flowgames.vision_launcher",
    scope="flowgames.vision_launcher",
    with_metrics=True,
)

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


class CommandNode(TinyNode):
    """Node that monitors vision outputs and sends control commands."""

    def __init__(
        self, *, network_config: TinyNetworkConfig, verbose: bool = False
    ) -> None:
        """Initialize the node and its output message counters."""
        super().__init__(name=Nodes.COMMANDER, network_config=network_config)
        self.vision_node_state = "starting"
        self.verbose = verbose
        self.image_count = 0
        self.flow_count = 0
        self.seeding_density_count = 0

    def wait_for_ready(self, *, timeout: float = 15.0) -> bool:
        """Wait for the camera node to report ready state."""
        start_time = time.perf_counter()
        logger.info("Waiting for camera node to be ready...")
        while time.perf_counter() - start_time < timeout:
            if self.vision_node_state == "ready":
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                logger.info(f"Camera node ready after {elapsed_ms:.2f}ms")
                return True
            time.sleep(POLLING_TIME_S)
        logger.error(
            f"Timeout waiting for camera node ready state after {timeout}s"
        )
        return False

    def send_command(self, *, command_data: dict[str, Any]) -> None:
        """Send a command to the vision node."""
        logger.info(f"Sending command: {command_data}")
        self.publish(Topics.VISION_COMMAND, command_data)  # type: ignore[attr-defined]

    def on_vision_images(self, msg: Any) -> None:
        """Callback for receiving image pairs."""
        self.image_count += 1
        if self.verbose:
            shape = getattr(msg, "shape", None)
            logger.info(f"Image message #{self.image_count}, shape={shape}")

    def on_vision_flow(self, msg: Any) -> None:
        """Callback for receiving flow fields."""
        self.flow_count += 1
        if self.verbose:
            shape = getattr(msg, "shape", None)
            logger.info(f"Flow message #{self.flow_count}, shape={shape}")

    def on_vision_seeding_density(self, msg: Any) -> None:
        """Callback for receiving seeding density estimates."""
        self.seeding_density_count += 1
        if self.verbose:
            logger.info(
                f"Seeding density message #{self.seeding_density_count}: {msg}"
            )

    def on_info(self, info_data: dict[str, Any]) -> None:
        """Callback for receiving info messages from the camera node."""
        logger.info(f"Received info: {info_data}")
        info = FlowGamesInfo.from_dict(info_data)
        self.vision_node_state = info.state


def worker_camera() -> None:
    """Worker process that runs the camera launcher."""
    # The hardware camera drives the laser and rectifies with the
    # calibration homography; the sim backend needs neither.
    require = (
        ("camera_config.laser_port", "camera_config.homography")
        if RUN_ON_HARDWARE
        else ()
    )
    vision_config = load_local_config(
        "camera_optolution",
        path=str(CONFIG_DIR / "vision.yaml"),
        require=require,
    )
    vision_config["name"] = Nodes.VISION
    vision_config["run_start_time"] = time.perf_counter()
    vision_config["info_topic"] = Topics.INFO

    agents_config = AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=1234,
        env_agent_server_name="flowgames.server",
        agents={},
    )

    launch_camera(vision_config, agents_config, NETWORK_CONFIG)


def _silent_streams(commander: CommandNode, minimum: int) -> list[str]:
    """Name the monitored streams that stayed below ``minimum`` messages."""
    counts = {
        "images": commander.image_count,
        "flow": commander.flow_count,
        "seeding_density": commander.seeding_density_count,
    }
    return [name for name, count in counts.items() if count < minimum]


def main(
    duration: float = 30.0,
    verbose: bool = False,
    no_wandb: bool = False,
    min_messages: int = 1,
) -> int:
    """Start worker process, monitor outputs, and stop camera node.

    Returns:
        ``0`` when the camera node came up, every monitored stream
        delivered at least ``min_messages`` messages, and the worker
        terminated within its join timeout; ``1`` otherwise. The exit
        code is what makes this script usable as a gate -- a run that
        receives no images must fail, not report success.
    """
    # Attached here rather than at import time so importing this module
    # (e.g. for --help) never starts a goggles host or a W&B run.
    attach_console()
    attach_wandb(
        "vision_launcher_analysis",
        {"duration": duration},
        enabled=not no_wandb,
    )
    logger.info("Starting Vision Launcher Analysis...")

    worker = portal.Process(
        worker_camera,
        name="vision_camera_worker",
        start=True,
    )
    logger.info(f"Camera worker started pid={worker.pid}")

    failures: list[str] = []
    try:
        commander = CommandNode(network_config=NETWORK_CONFIG, verbose=verbose)
        logger.info("Commander node initialized")

        if not commander.wait_for_ready(timeout=15.0):
            logger.error("Camera node failed to reach ready state")
            failures.append("camera node never reported ready")
        else:
            start_episode_cmd = FlowGamesCmd(
                command="start_episode",
                data={"episode_start_time": time.perf_counter()},
            )
            commander.send_command(command_data=start_episode_cmd.to_dict())
            logger.info("Sent start_episode command to camera node")

            start_time = time.perf_counter()
            while time.perf_counter() - start_time < duration:
                logger.info(
                    "Validation running... "
                    f"images={commander.image_count}, "
                    f"flow={commander.flow_count}, "
                    f"seeding_density={commander.seeding_density_count}"
                )
                time.sleep(5)

            logger.info(
                "Validation complete. "
                f"received images={commander.image_count}, "
                f"flow={commander.flow_count}, "
                f"seeding_density={commander.seeding_density_count}"
            )

            silent = _silent_streams(commander, min_messages)
            if silent:
                logger.error(
                    f"Streams below {min_messages} message(s): "
                    f"{', '.join(silent)}"
                )
                failures.append(f"silent streams: {', '.join(silent)}")

            stop_cmd = FlowGamesCmd.from_dict({"command": "stop"})
            commander.send_command(command_data=stop_cmd.to_dict())

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        failures.append("interrupted by user")
    finally:
        worker.join(timeout=30)
        if worker.running:
            logger.warning("Worker process did not terminate gracefully.")
            failures.append("worker did not terminate within 30s")
        logger.info("Worker process terminated")

    if failures:
        logger.error(f"Validation FAILED: {'; '.join(failures)}")
        return 1
    logger.info("Validation PASSED")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Vision Launcher Analysis - Monitor images, flow, and seeding"
            " density"
        )
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Duration to run the analysis (seconds).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Do not attach the W&B handler (console output only).",
    )
    parser.add_argument(
        "--min-messages",
        type=int,
        default=1,
        help="Messages each monitored stream must deliver to pass.",
    )
    args = parser.parse_args()

    exit_code = main(
        duration=args.duration,
        verbose=args.verbose,
        no_wandb=args.no_wandb,
        min_messages=args.min_messages,
    )
    gg.finish()
    raise SystemExit(exit_code)

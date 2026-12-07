"""Channel and camera nodes for action-paced tracking simulation."""

import time
from functools import partial
from queue import Empty, Queue
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import create_component_loggers, set_loggers
from flowgames.sim_water_channel.channel import ChannelConfig
from flowgames.sim_water_channel.channel_tracking import channel_tracking_law
from flowgames.sim_water_channel.publisher import ChannelPublisher
from flowgames.vision.camera import CameraConfig
from flowgames.vision.synthetic import CameraSim

ACTION = "channel_tracking.force"
SCENE = "channel_tracking.scene"
OBSERVATIONS = {
    name: f"channel_tracking.{name}"
    for name in ("images", "truth", "velocity", "rms", "numerics", "step")
}


class TrackingChannel(ChannelPublisher):
    """Advance the core water-channel law once per accepted force command."""

    law = staticmethod(channel_tracking_law)

    def __init__(
        self, config: dict[str, Any], network: TinyNetworkConfig
    ) -> None:
        """Bind the physical law to the channel's command and scene topics."""
        self.pending: Queue[Any] = Queue(maxsize=1)
        self.seeds = config["seeds"]
        self.parameters = dict(config["parameters"])
        super().__init__(
            config=ChannelConfig(
                name=config["name"],
                cmd_topic=config["command_topic"],
                info_topic=config["info_topic"],
                sensor_publish_hz={
                    SCENE: 1 / self.parameters["task"]["cadence"]
                },
                state_update_config=self.parameters,
                first_episode_number=config["first_episode_number"],
            ),
            network_config=network,
            update_state_fn=self.law,
        )

    def on_actuator_topic(self, topic: str, data: Any) -> None:
        """Queue a force command; the launcher owns fluid integration."""
        del topic
        self.pending.put_nowait(data)

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        if cmd.command != "reset":
            super()._on_cmd(cmd)
            return
        self.simulator.reset()
        self.simulator.update_state_fn = partial(
            self.law,
            {**self.parameters, "seed": self.seeds[self.episode_number]},
        )
        self.ready()

    def on_cmd(self, cmd_dict: dict) -> None:
        """Apply lifecycle commands and expose the initial unforced pair."""
        super().on_cmd(cmd_dict)
        if cmd_dict["command"] == "start_episode":
            self.pending.put_nowait(None)

    def process(self, action: Any) -> None:
        """Integrate one interval and publish its material scene."""
        if action is not None:
            self.simulator.record_actuators({ACTION: action})
        self.simulator.update_state()
        for future in self.publish(
            SCENE, self.simulator.get_sensor_value(SCENE)
        ):
            future.result(timeout=120)


class TrackingCamera(ComponentNode):
    """Expose material particles and publish images and aligned diagnostics."""

    def __init__(
        self, config: dict[str, Any], network: TinyNetworkConfig
    ) -> None:
        """Construct a core simulated camera and its scene subscription."""
        self.episode_number = config["first_episode_number"]
        self.is_stopping = False
        self.pending: Queue[Any] = Queue(maxsize=1)
        self.imaging = config["camera"]
        size, pad = self.imaging["size"], self.imaging["pad"]
        self.camera = CameraSim(
            CameraConfig(
                image_width=size,
                image_height=size,
                sim_config={
                    "image_shape": [size, size],
                    "position_bounds": [size + 2 * pad, size + 2 * pad],
                    "img_offset": [pad, pad],
                },
            )
        )
        self.set_loggers()
        super().__init__(
            name=config["name"],
            network_config=network,
            info_topic=config["info_topic"],
        )

    def set_loggers(self) -> None:
        """Use the core simulated camera's component loggers."""
        self.camera.set_loggers()

    def stop(self) -> None:
        """Stop accepting exposures and release the camera."""
        self.is_stopping = True
        self.camera.close()

    def on_scene(self, scene: dict[str, Any]) -> None:
        """Queue one material scene without blocking the transport callback."""
        self.pending.put_nowait(scene)

    def process(self, scene: dict[str, Any]) -> None:
        """Render and deliver a complete observation to the environment."""
        frames = [
            self.render(scene[key]) for key in ("particles0", "particles1")
        ]
        values = {**scene, "images": np.stack(frames)}
        for name, topic in OBSERVATIONS.items():
            # Setup drops measurements until every component acknowledges
            # start_episode. Retry rejected deliveries without advancing time.
            while not self.is_stopping:
                accepted = [
                    f.result(timeout=120)
                    for f in self.publish(topic, values[name])
                ]
                if all(accepted):
                    break
                time.sleep(0.005)

    def render(self, particles: Any) -> np.ndarray:
        """Expose material particles in the calibrated camera area."""
        size = self.imaging["size"]
        positions = np.asarray(particles) * size / self.imaging["length"]
        positions = np.concatenate(
            [np.add(positions, [i * size, 0]) for i in (-1, 0, 1)]
        )
        self.camera.set_particles(
            positions,
            diameter=self.imaging["diameter"],
            intensity=self.imaging["intensity"],
            periodic=False,
        )
        return self.camera.grab_image()


def _launch(
    node_type: Any, config: dict[str, Any], network: TinyNetworkConfig
) -> None:
    loggers = create_component_loggers(
        name=config["name"],
        first_episode_number=config["first_episode_number"],
        run_start_time=config["run_start_time"],
    )
    set_loggers(*loggers)
    node = node_type(config, network)
    node.ready()
    try:
        with gg.GracefulShutdown() as shutdown:
            while not node.is_stopping and not shutdown.stop:
                try:
                    value = node.pending.get(timeout=0.05)
                except Empty:
                    continue
                node.process(value)
    except Exception as error:
        node.fatal(str(error))
        raise
    finally:
        node.stop()
        node.terminated()
        gg.finish()


def launch_channel(
    config: dict[str, Any], _: AgentsConfig, network: TinyNetworkConfig
) -> None:
    """Launch the environment-managed channel_tracking water channel."""
    _launch(TrackingChannel, config, network)


def launch_camera(
    config: dict[str, Any], _: AgentsConfig, network: TinyNetworkConfig
) -> None:
    """Launch the environment-managed simulated particle camera."""
    _launch(TrackingCamera, config, network)

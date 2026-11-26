"""Pressure-channel components using the common simulation lifecycle."""

import time
from dataclasses import asdict
from typing import Any

import goggles as gg
import jax.numpy as jnp
import numpy as np
import portal
from tinyros import TinyNetworkConfig

from experiments.quieting.actor import EnvironmentActor
from experiments.quieting.components import (
    ACTION,
    QuietingCamera,
    QuietingChannel,
    _launch,
)
from experiments.quieting.config import Controller, Objective
from experiments.quieting.controller import PID
from experiments.quieting.metrics import score
from experiments.quieting.runtime import (
    build_simulation_configs,
    run_environment,
)
from flowgames.agents.types import AgentsConfig
from flowgames.sim_water_channel.pressure_channel import (
    Channel,
    ChannelConfig,
    pressure_channel_law,
)
from flowgames.utils import flag_to_bool
from flowgames.vision.estimators import make_pair_estimator


class PressureChannel(QuietingChannel):
    """Apply the pressure model to commands routed by the environment."""

    law = staticmethod(pressure_channel_law)


class PressureCamera(QuietingCamera):
    """Render periodic streamwise tracers without wrapping across the walls."""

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


def launch_channel(
    config: dict, _: AgentsConfig, network: TinyNetworkConfig
) -> None:
    """Run the pressure model with command-paced integration."""
    _launch(PressureChannel, config, network)


def launch_camera(
    config: dict, _: AgentsConfig, network: TinyNetworkConfig
) -> None:
    """Run the particle camera with the shared observation delivery rules."""
    _launch(PressureCamera, config, network)


class PressureActor(EnvironmentActor):
    """Use an ordinary FlowGym estimator as bounded velocity feedback."""

    def __init__(self, raw: dict, client: Any, agent_id: str) -> None:
        """Initialize the configured estimator and feedback projection."""
        super().__init__(client, agent_id)
        self.raw = raw
        stride = raw.get("recording_stride", 1)
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("recording_stride must be a positive integer")
        self.task = ChannelConfig(**raw["task"])
        self.model = Channel(self.task)
        self.control = Controller(**raw["controller"])
        self.objective = Objective(**raw["objective"])
        size = raw["camera"]["size"]
        self.displacement_scale = size / self.task.length * self.task.cadence
        self.estimate = make_pair_estimator(raw["estimator"], (size, size))

    def record(self, job: dict, logger: gg.GogglesLogger) -> None:
        """Save images, estimates, exact displacements, commands, and scores."""
        task = self.task
        horizon = round(task.horizon / task.cadence)
        observation = self.observation(0)
        controller = None
        traces, commands = [], []
        logger.artifact(
            {
                "config": self.raw,
                "seed": job["seed"],
                "pressure_pulses": self.model.schedule(job["seed"]).tolist(),
            },
            step=0,
            name="episode",
            format="json",
            async_mode=False,
        )
        logger.image(
            observation["images"][0], step=0, name="frame", async_mode=False
        )
        for step in range(horizon):
            previous, current = (
                jnp.asarray(im, dtype=jnp.float32)
                for im in observation["images"]
            )
            flow = np.asarray(self.estimate(previous, current))
            if not np.isfinite(flow).all():
                raise FloatingPointError("Nonfinite estimated flow")
            feedback = self.model.feedback(
                flow[..., 0].mean(axis=1) / self.displacement_scale
            )
            if controller is None:
                controller = PID(self.control, task.cadence, feedback)
            command = controller.command(feedback)
            self.act({ACTION: np.r_[step, command]})
            response = self.observation(step + 1)
            if step % self.raw.get("recording_stride", 1) == 0:
                if self.raw.get("recording_stride", 1) > 1 and step:
                    logger.image(
                        observation["images"][0],
                        step=step,
                        name="frame",
                        async_mode=False,
                    )
                logger.image(
                    observation["images"][1],
                    step=step + 1,
                    name="frame",
                    async_mode=False,
                )
                for name, field in (
                    ("estimate", flow),
                    ("truth", observation["truth"]),
                ):
                    logger.vector_field(
                        field, step=step + 1, name=name, async_mode=False
                    )
            logger.push(
                {
                    "commands": command,
                    "feedback": feedback,
                    "rms": response["rms"],
                    "aepe": float(
                        np.linalg.norm(
                            flow - observation["truth"], axis=-1
                        ).mean()
                    ),
                },
                step=step + 1,
                time=step * task.cadence,
                async_mode=False,
            )
            traces.append(response["rms"])
            commands.append(command)
            observation = response
        self.act({})
        logger.artifact(
            score(
                np.asarray(traces),
                np.asarray(commands),
                task.dt,
                np.asarray(self.control.limits(task.local_count + 1)),
                self.objective,
            ),
            step=horizon,
            name="summary",
            format="json",
            async_mode=False,
        )


def launch_actor(
    config: dict, agents: AgentsConfig, _: TinyNetworkConfig
) -> None:
    """Run each seeded episode through the shared observation/action API."""
    client = portal.Client(
        f"127.0.0.1:{agents.env_agent_rpc_port}", logging=False, maxinflight=1
    )
    try:
        actor = PressureActor(config["study"], client, config["agent_id"])
        for job in config["jobs"]:
            logger = gg.get_logger(
                __name__,
                scope=job["scope"],
                with_metrics=True,
                seed=job["seed"],
            )
            actor.record(job, logger)
        while True:
            feedback = client.get_obs(config["agent_id"]).result(timeout=30)
            if feedback is None:
                raise RuntimeError("Environment returned no shutdown feedback")
            if flag_to_bool(feedback.get("run_done", False)):
                break
            time.sleep(0.005)
    finally:
        client.close()
        gg.finish()


def run(raw: dict[str, Any], jobs: list[dict[str, Any]]) -> None:
    """Launch simulated episodes with the configured FlowGym estimator."""
    task = ChannelConfig(**raw["task"])
    control = Controller(**raw["controller"])
    raw = {
        **raw,
        "task": asdict(task),
        "camera": {**raw["camera"], "length": task.length},
    }
    configs = build_simulation_configs(
        raw,
        jobs,
        intervals=round(task.horizon / task.cadence),
        bounds=control.limits(task.local_count + 1),
    )
    configs["launcher_fns"] = {
        "channel": launch_channel,
        "camera": launch_camera,
        "actor": launch_actor,
    }
    run_environment(configs)

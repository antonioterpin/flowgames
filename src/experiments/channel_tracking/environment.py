"""Pressure-channel components using the common simulation lifecycle."""

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
import portal
from tinyros import TinyNetworkConfig

from experiments.channel_tracking.client import ChannelTrackingClient
from experiments.channel_tracking.components import (
    ACTION,
    TrackingCamera,
    TrackingChannel,
    _launch,
)
from experiments.channel_tracking.config import Controller
from experiments.channel_tracking.controller import PI
from experiments.channel_tracking.runtime import (
    build_simulation_configs,
    run_environment,
)
from flowgames.agents.types import AgentsConfig
from flowgames.sim_water_channel.channel_tracking import (
    Channel,
    ChannelConfig,
)
from flowgames.utils import flag_to_bool
from flowgames.vision.estimators import PairChoiceEstimator, make_pair_estimator

from .metrics import tracking_score


def launch_channel(
    config: dict, _: AgentsConfig, network: TinyNetworkConfig
) -> None:
    """Run the pressure model with command-paced integration."""
    _launch(TrackingChannel, config, network)


def launch_camera(
    config: dict, _: AgentsConfig, network: TinyNetworkConfig
) -> None:
    """Run the particle camera with the shared observation delivery rules."""
    _launch(TrackingCamera, config, network)


class TrackingActor(ChannelTrackingClient):
    """Use an ordinary FlowGym estimator as bounded velocity feedback."""

    def __init__(
        self,
        raw: dict[str, Any],
        client: Any,
        agent_id: str,
        *,
        estimate: PairChoiceEstimator | None = None,
    ) -> None:
        """Initialize the configured estimator and feedback projection."""
        super().__init__(client, agent_id)
        self.raw = raw
        stride = raw.get("recording_stride", 1)
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("recording_stride must be a positive integer")
        self.task = ChannelConfig(**raw["task"])
        self.model = Channel(self.task)
        self.control = Controller(**raw["controller"])
        size = raw["camera"]["size"]
        self.displacement_scale = size / self.task.length * self.task.cadence
        self.target_profile = self.model.target_profile(
            np.arange(size) * self.task.length / size
        )
        self.unit_target_profile = (
            self.model.basis(np.arange(size) * self.task.length / size)
            @ self.model.unit_target_modes
        )
        self.feedback_source = raw.get("feedback_source", "estimate")
        if self.feedback_source not in {"estimate", "ideal", "none"}:
            raise ValueError("Unknown feedback_source")
        self.estimate = (
            estimate
            if estimate is not None
            else (
                make_pair_estimator(
                    raw["estimator"], (size, size), return_choice=True
                )
                if self.feedback_source == "estimate"
                else None
            )
        )

    def _field(
        self, previous: jax.Array, current: jax.Array, truth: np.ndarray
    ) -> tuple[jax.Array | np.ndarray, int]:
        if self.estimate is not None:
            flow, choice = self.estimate(previous, current)
            return flow, int(choice)
        return truth, -1

    def record(self, job: dict, logger: gg.GogglesLogger) -> None:
        """Save images, estimates, exact displacements, commands, and scores."""
        task = self.task
        self.model.set_target_seed(job["seed"])
        horizon = round(task.horizon / task.cadence)
        observation = self.observation(0)
        controller = None
        traces, commands = [], []
        profiles, velocities, estimates, feedbacks, errors = [], [], [], [], []
        choices, timings = [], []
        image_feedback = self.estimate is not None
        logger.artifact(
            {
                "config": self.raw,
                "seed": job["seed"],
                "target_switch_time_s": self.model.target_switch_time,
                "pressure_acceleration_m_s2": task.base_pressure,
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
            target = self.unit_target_profile * self.model.target_speed(
                step * task.cadence
            )
            previous, current = (
                jnp.asarray(im, dtype=jnp.float32)
                for im in observation["images"]
            )
            started = time.perf_counter()
            estimated, choice = self._field(
                previous, current, observation["truth"]
            )
            flow = np.asarray(estimated)
            timings.append(1000 * (time.perf_counter() - started))
            choices.append(choice)
            if not np.isfinite(flow).all():
                raise FloatingPointError("Nonfinite estimated flow")
            feedback = self.model.feedback(
                flow[..., 0].mean(axis=1) / self.displacement_scale - target
            )
            if controller is None:
                controller = PI(self.control, task.cadence, feedback)
            command = (
                np.zeros(task.actuator_count)
                if self.feedback_source == "none"
                else controller.command(feedback)
            )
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
                    (
                        ("estimate", flow),
                        ("truth", observation["truth"]),
                    )
                    if self.raw.get("record_flow_fields", True)
                    else ()
                ):
                    logger.vector_field(
                        field, step=step + 1, name=name, async_mode=False
                    )
            aepe = float(
                np.linalg.norm(flow - observation["truth"], axis=-1).mean()
            )
            logger.push(
                {
                    "commands": command,
                    "feedback": feedback,
                    "rms": response["rms"],
                    "choice": choice,
                    "target_center_speed": float(
                        self.model.target_speed(step * task.cadence)
                    ),
                    **({"aepe": aepe} if image_feedback else {}),
                },
                step=step + 1,
                time=step * task.cadence,
                async_mode=False,
            )
            # Small views can otherwise retain the full observation buffer.
            traces.append(np.asarray(response["rms"]).copy())
            commands.append(command)
            profiles.append(np.asarray(observation["truth"])[:, 0, 0].copy())
            velocities.append(np.asarray(observation["velocity"]).copy())
            estimates.append(flow[..., 0].mean(axis=1))
            feedbacks.append(feedback)
            errors.append(aepe if image_feedback else np.nan)
            observation = response
        self.act({})
        directory = Path(
            job.get(
                "directory", str(Path(self.raw["output"]) / str(job["seed"]))
            )
        )
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "trajectory.tmp.npz",
            displacement_profile=np.asarray(profiles, dtype=np.float32),
            velocity_profile=np.asarray(velocities, dtype=np.float32),
            target_velocity_profile=(
                self.model.target_speed(np.arange(horizon) * task.cadence)[
                    :, None
                ]
                * self.unit_target_profile
                if task.target_speeds
                else self.target_profile
            ),
            target_center_speed=self.model.target_speed(
                np.arange(horizon) * task.cadence
            ),
            estimated_profile=np.asarray(estimates, dtype=np.float32),
            rms=np.asarray(traces),
            commands=np.asarray(commands),
            feedback=np.asarray(feedbacks),
            aepe=np.asarray(errors),
            choice=np.asarray(choices),
            estimation_ms=np.asarray(timings),
            time=np.arange(horizon) * task.cadence,
        )
        (directory / "trajectory.tmp.npz").replace(directory / "trajectory.npz")
        logger.artifact(
            tracking_score(
                traces,
                task.dt,
                self.model.target_speed(np.arange(horizon) * task.cadence),
                normalization_speed=self.raw.get("tracking_error_scale"),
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
        actor = TrackingActor(config["study"], client, config["agent_id"])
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
        bounds=control.limits(task.actuator_count),
    )
    configs["launcher_fns"] = {
        "channel": launch_channel,
        "camera": launch_camera,
        "actor": launch_actor,
    }
    run_environment(configs)

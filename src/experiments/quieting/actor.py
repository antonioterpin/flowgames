"""Quieting actor: observe image pairs and submit forces through the env RPC."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
import portal
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesAction
from flowgames.sim_water_channel.quieting import TAU, Solver
from flowgames.utils import flag_to_bool
from flowgames.vision.estimators import PairEstimator, make_pair_estimator

from .components import ACTION, OBSERVATIONS
from .config import Study, from_config
from .controller import PID
from .episode import FIXED
from .recording import record_episode
from .training import load_selector


class EnvironmentActor:
    """Exchange indexed image observations and actions with the environment."""

    def __init__(self, client: Any, agent_id: str) -> None:
        """Bind the environment client and agent identifier."""
        self.client, self.agent_id = client, agent_id

    def observation(self, step: int) -> dict[str, Any]:
        """Wait for a complete, correctly sequenced environment observation."""
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            feedback = self.client.get_obs(self.agent_id).result(timeout=30)
            if flag_to_bool(feedback.get("run_done", False)):
                raise RuntimeError(
                    "Environment stopped before the quieting horizon"
                )
            if flag_to_bool(feedback.get("ready", False)):
                obs = {
                    name: feedback["observation"][topic]
                    for name, topic in OBSERVATIONS.items()
                }
                if int(obs["step"]) != step:
                    raise RuntimeError(
                        f"Expected quieting pair {step}, received {obs['step']}"
                    )
                return obs
            time.sleep(0.005)
        raise TimeoutError(f"Timed out waiting for quieting pair {step}")

    def act(self, actions: dict[str, Any]) -> None:
        """Submit a FlowGamesAction and require environment acceptance."""
        action = FlowGamesAction(agent_id=self.agent_id, actions=actions)
        if not self.client.perform_action(action.to_dict()).result(timeout=30):
            raise RuntimeError("Environment rejected quieting action")


class QuietingActor(EnvironmentActor):
    """Select image-based feedback and act through the environment."""

    def __init__(self, study: Study, client: Any, agent_id: str) -> None:
        """Construct the estimator library and environment client binding."""
        super().__init__(client, agent_id)
        self.study = study
        self.estimators = tuple(
            make_pair_estimator(c, (study.camera.size, study.camera.size))
            for c in study.estimators
        )
        self.scale = study.camera.size / TAU
        self.errors = jax.jit(
            lambda flows, truth: jnp.mean(
                jnp.linalg.norm(flows - truth[None], axis=-1), axis=(1, 2)
            )
        )
        self.solvers: dict[tuple[float, float], Solver] = {}

    def rollout(self, job: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Yield each observed pair with its command's measured response."""
        study, task = self.study, self.study.task
        center = task.centers[job["seed"] % len(task.centers)]
        if center not in self.solvers:
            self.solvers[center] = Solver(task, center, study.camera.size)
        solver = self.solvers[center]
        selector = None
        if job.get("selector"):
            selector, signature = load_selector(study, Path(job["selector"]))
            if signature != job["checkpoint"]:
                raise ValueError("Quieting selector checkpoint changed")
        observation = self.observation(0)
        controller = None
        for step in range(task.intervals):
            previous, current = (
                jnp.asarray(frame, dtype=jnp.float32)
                for frame in observation["images"]
            )
            truth = jnp.asarray(observation["truth"])
            feedback = self._feedback(
                solver,
                job["method"],
                previous,
                current,
                truth,
                selector=selector,
            )
            if controller is None:
                controller = PID(
                    study.controller, task.cadence, feedback["observed"]
                )
            command = (
                np.zeros(2, dtype=np.float32)
                if job["method"] == "uncontrolled"
                else controller.command(feedback["observed"])
            )
            self.act({ACTION: np.concatenate([[step], command])})
            response = self.observation(step + 1)
            flows = feedback.pop("_flows")
            snapshot = {}
            if (
                job.get("save_fields", False)
                and step % study.snapshot_stride == 0
            ):
                snapshot = {
                    "truth": np.asarray(truth),
                    "estimates": np.asarray(flows),
                    "velocity": observation["velocity"],
                }
            yield {
                "previous": observation["images"][0],
                "current": observation["images"][1],
                "truth": observation["truth"],
                "commands": command,
                "rms": response["rms"],
                "_snapshot": snapshot,
                "_numerics": (
                    dict(
                        zip(
                            ("divergence", "enstrophy_tail", "courant"),
                            map(float, response["numerics"]),
                        )
                    )
                    if step == task.intervals - 1
                    else {}
                ),
                **feedback,
            }
            observation = response
        # A final empty action acknowledges consumption of the response. The
        # env's step budget then ends the episode without another fluid step.
        self.act({})

    def _feedback(
        self,
        solver: Solver,
        method: str,
        previous: jax.Array,
        current: jax.Array,
        truth: jax.Array,
        *,
        selector: PairEstimator | None,
    ) -> dict[str, Any]:
        flows = jnp.stack(
            [estimate(previous, current) for estimate in self.estimators]
        )
        epe = np.asarray(self.errors(flows, truth))
        window_epe = np.asarray(solver.window_epe(flows, truth))
        scale = self.scale * self.study.task.cadence
        ideal = solver.feedback(truth / scale)
        modal = jax.vmap(solver.feedback)(flows / scale)
        choice = FIXED.get(method, -1)
        if method in ("whole_frame_oracle", "window_oracle"):
            errors = epe if method == "whole_frame_oracle" else window_epe
            choice = int(np.argmin(errors[:2]))
        elif selector is not None and method not in FIXED:
            choice = int(selector(previous, current))
            if choice not in (0, 1):
                raise ValueError(
                    "ART of PIV must select one of two specialists"
                )
        observed = np.asarray(
            ideal if choice < 0 else solver.feedback(flows[choice] / scale)
        )
        if not all(
            np.isfinite(value).all() for value in (epe, modal, observed)
        ):
            raise FloatingPointError("Nonfinite quieting feedback")
        return {
            "choice": choice,
            "epe": epe,
            "window_epe": window_epe,
            "observed": observed,
            "ideal_observed": np.asarray(ideal),
            "modal_estimates": np.asarray(modal),
            "_flows": flows,
        }


def launch_actor(
    config: dict[str, Any], agents: AgentsConfig, _: TinyNetworkConfig
) -> None:
    """Run collection/evaluation jobs using the standard environment RPC."""
    client = portal.Client(
        f"127.0.0.1:{agents.env_agent_rpc_port}", logging=False, maxinflight=1
    )
    try:
        study = from_config(config["study"])
        actor = QuietingActor(study, client, config["agent_id"])
        for job in config["jobs"]:
            logger = gg.get_logger(
                __name__,
                scope=job["scope"],
                with_metrics=True,
                seed=job["seed"],
                method=job["method"],
                split=job.get("split", "evaluation"),
            )
            record_episode(study, job, actor.rollout(job), logger=logger)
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

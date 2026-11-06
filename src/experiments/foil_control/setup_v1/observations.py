"""Independent additions, removals and masking of foil policy inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Topics

DEFAULT_OBSERVATIONS = ("joint_angles", "forces")
OBSERVATION_KEYS = {
    "joint_angles": Topics.FOIL_JOINT_ANGLES,
    "forces": Topics.LOADCELL_FORCES,
    "lift": "loadcell.lift",
    "drag": "loadcell.drag",
    "flow": Topics.VISION_FLOW,
    "episode_time": "episode.time",
    "previous_action": "agent.previous_action",
}


@dataclass(frozen=True)
class FoilObservations:
    """Policy inputs and the sensor topics needed to construct them."""

    names: tuple[str, ...] = DEFAULT_OBSERVATIONS
    zero: frozenset[str] = frozenset()
    horizon: int = 1
    flow_shape: tuple[int, int, int] = (64, 64, 2)

    @property
    def sources(self) -> list[str]:
        """Subscribe only to live sensors, deduplicating force components."""
        return list(
            dict.fromkeys(
                (
                    Topics.LOADCELL_FORCES
                    if name in {"lift", "drag"}
                    else OBSERVATION_KEYS[name]
                )
                for name in self.names
                if name not in self.zero
                and name not in {"episode_time", "previous_action"}
            )
        )

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Shapes of the effective policy inputs, including masked inputs."""
        shapes: dict[str, tuple[int, ...]] = {
            "joint_angles": (7,),
            "forces": (2,),
            "lift": (1,),
            "drag": (1,),
            "flow": self.flow_shape,
            "episode_time": (1,),
            "previous_action": (7,),
        }
        return {OBSERVATION_KEYS[name]: shapes[name] for name in self.names}

    def __call__(self, sensors: dict, step: int, actions: dict) -> dict:
        """Select sensors and derive time/action inputs; omit hidden signals."""
        result = {}
        for name in self.names:
            key = OBSERVATION_KEYS[name]
            if name in self.zero:
                value = np.zeros(self.shapes[key], dtype=np.float32)
            elif name == "episode_time":
                value = np.array(
                    [min(step / self.horizon, 1.0)], dtype=np.float32
                )
            elif name == "previous_action":
                value = np.asarray(
                    actions.get(Topics.FOIL_TARGET_ANGLES, np.zeros(7)),
                    dtype=np.float32,
                ).copy()
            elif name in {"lift", "drag"}:
                index = 0 if name == "lift" else 1
                value = np.asarray(sensors[Topics.LOADCELL_FORCES])[
                    index : index + 1
                ]
            else:
                value = sensors[key]
            result[key] = value
        return result


def resolve_observations(
    agent: Mapping[str, Any], horizon: int
) -> FoilObservations:
    """Apply explicit changes to the default joint-angle and force inputs."""
    if "observations" in agent:
        raise ValueError(
            "Use agent.add_observations and agent.remove_observations "
            "instead of agent.observations."
        )
    changes = []
    for field in (
        "add_observations",
        "remove_observations",
        "zero_observations",
    ):
        values = agent.get(field, [])
        if not isinstance(values, (list, tuple)) or any(
            not isinstance(name, str) or name not in OBSERVATION_KEYS
            for name in values
        ):
            raise ValueError(
                f"agent.{field} must be a list drawn from "
                f"{list(OBSERVATION_KEYS)}."
            )
        changes.append(set(values))
    add, remove, zero = changes
    if add & remove:
        raise ValueError("Cannot add and remove the same observation.")
    selected = (set(DEFAULT_OBSERVATIONS) | add) - remove
    if not selected:
        raise ValueError("Keep at least one observation, such as episode_time.")
    if not zero <= selected:
        raise ValueError("Only selected observations can be zeroed.")
    if (add or remove or zero) and agent["type"] not in {"ppo", "dreamer"}:
        raise ValueError(
            "Observation changes are supported by PPO and Dreamer."
        )
    if horizon <= 0:
        raise ValueError("max_steps_per_episode must be positive.")
    return FoilObservations(
        tuple(name for name in OBSERVATION_KEYS if name in selected),
        frozenset(zero),
        horizon,
    )

"""Independent additions, removals and masking of foil policy inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Topics
from experiments.shared.force_metrics import lift_to_drag
from experiments.shared.observations import resolve_observation_names

DEFAULT_OBSERVATIONS = ("joint_angles", "forces")
# Inputs computed from the load cell's (lift, drag) reading.
FORCE_DERIVED = frozenset({"lift", "drag", "lift_to_drag"})
OBSERVATION_KEYS = {
    "joint_angles": Topics.FOIL_JOINT_ANGLES,
    "forces": Topics.LOADCELL_FORCES,
    "force_mean": Topics.FORCE_MEAN,
    "lift": "loadcell.lift",
    "drag": "loadcell.drag",
    "lift_to_drag": "loadcell.lift_to_drag",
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
                    if name in FORCE_DERIVED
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
            "force_mean": (3,),
            "lift": (1,),
            "drag": (1,),
            "lift_to_drag": (1,),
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
            elif name == "lift_to_drag":
                # The per-step L/D reward's ratio, drag floored at 1 mN.
                lift, drag = np.asarray(sensors[Topics.LOADCELL_FORCES])
                value = np.array(
                    [lift_to_drag(float(lift), float(drag))], dtype=np.float32
                )
            else:
                value = sensors[key]
            result[key] = value
        return result


def resolve_observations(
    agent: Mapping[str, Any], horizon: int, *, mean_lift_to_drag: bool = False
) -> FoilObservations:
    """Apply explicit changes to the default joint-angle and force inputs."""
    defaults = DEFAULT_OBSERVATIONS
    if mean_lift_to_drag and agent["type"] in {"ppo", "dreamer"}:
        defaults += ("force_mean", "episode_time")
    names, zero = resolve_observation_names(
        agent,
        horizon,
        available=tuple(OBSERVATION_KEYS),
        defaults=defaults,
    )
    return FoilObservations(names, zero, horizon)

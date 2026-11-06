"""Independent policy inputs over finite wing feedback and optional flow."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments.multielementwing_control.setup_v1.configs.network import Topics
from experiments.multielementwing_control.setup_v1.forces import WingForces
from experiments.shared.observations import resolve_observation_names

DEFAULT_OBSERVATIONS = ("pose", "forces")
OBSERVATION_NAMES = (
    "pose",
    "forces",
    "lift",
    "drag",
    "flow",
    "episode_time",
    "previous_action",
)


@dataclass(frozen=True)
class WingObservations:
    """Select policy inputs without changing reward wings or action width.

    Scalar inputs retain the original vector topic and order. Flow has its
    own grid. Force components follow selected wing order unless summed.
    """

    forces: WingForces
    names: tuple[str, ...] = DEFAULT_OBSERVATIONS
    zero: frozenset[str] = frozenset()
    horizon: int = 1
    sum_forces: bool = False
    flow_shape: tuple[int, int, int] = (64, 64, 2)

    @property
    def sizes(self) -> dict[str, int]:
        """Widths of scalar inputs before concatenation."""
        controls = 3 * self.forces.active_elements
        count = 1 if self.sum_forces else len(self.forces.elements)
        return {
            "pose": controls,
            "forces": 2 * count,
            "lift": count,
            "drag": count,
            "episode_time": 1,
            "previous_action": controls,
        }

    @property
    def sources(self) -> list[str]:
        """Subscribe only to the sensors behind unmasked policy inputs."""
        live = set(self.names) - self.zero
        sources = []
        if live & {"pose", "forces", "lift", "drag"}:
            sources.append(Topics.OBSERVATION)
        if "flow" in live:
            sources.append(Topics.VISION_FLOW)
        return sources

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Keep the default five values per wing; size ablations explicitly."""
        width = sum(self.sizes[name] for name in self.names if name != "flow")
        shapes: dict[str, tuple[int, ...]] = (
            {Topics.OBSERVATION: (width,)} if width else {}
        )
        if "flow" in self.names:
            shapes[Topics.VISION_FLOW] = self.flow_shape
        return shapes

    def _force_values(self, sensors: dict) -> np.ndarray:
        count = self.forces.active_elements
        pairs = np.asarray(sensors[Topics.OBSERVATION])[3 * count :].reshape(
            count, 2
        )
        selected = pairs[[wing - 1 for wing in self.forces.elements]]
        return (
            selected.sum(axis=0, keepdims=True) if self.sum_forces else selected
        )

    def __call__(self, sensors: dict, step: int, actions: dict) -> dict:
        """Apply masks before reading sensors and omit every hidden input."""
        values = []
        result = {}
        for name in self.names:
            if name == "flow":
                result[Topics.VISION_FLOW] = (
                    np.zeros(self.flow_shape, dtype=np.float32)
                    if name in self.zero
                    else sensors[Topics.VISION_FLOW]
                )
                continue
            if name in self.zero:
                value = np.zeros(self.sizes[name], dtype=np.float32)
            elif name == "episode_time":
                value = np.array([min(step / self.horizon, 1.0)])
            elif name == "previous_action":
                value = np.asarray(
                    actions.get(Topics.ACTION, np.zeros(self.sizes[name]))
                )
            elif name == "pose":
                value = np.asarray(sensors[Topics.OBSERVATION])[
                    : self.sizes[name]
                ]
            else:
                pairs = self._force_values(sensors)
                value = (
                    pairs
                    if name == "forces"
                    else pairs[:, 0 if name == "lift" else 1]
                )
            values.append(np.asarray(value, dtype=np.float32).ravel())
        if values:
            result[Topics.OBSERVATION] = np.concatenate(values)
        return result


def resolve_observations(
    agent: Mapping[str, Any], horizon: int, active_elements: int
) -> WingObservations:
    """Resolve foil-equivalent ablations and independent observed wings."""
    names, zero = resolve_observation_names(
        agent,
        horizon,
        available=OBSERVATION_NAMES,
        defaults=DEFAULT_OBSERVATIONS,
    )
    elements = agent.get("observation_elements")
    summed = agent.get("sum_observed_forces", False)
    if not isinstance(summed, bool):
        raise ValueError("agent.sum_observed_forces must be a boolean")
    if (elements is not None or summed) and agent["type"] not in {
        "ppo",
        "dreamer",
    }:
        raise ValueError(
            "Observation changes are supported by PPO and Dreamer."
        )
    try:
        selection = WingForces.make(active_elements, elements)
    except ValueError as error:
        raise ValueError(
            str(error).replace("reward.elements", "agent.observation_elements")
        ) from error
    return WingObservations(selection, names, zero, horizon, summed)

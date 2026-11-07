"""Track alternating spatial targets using a learned flow estimator."""

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments.flow_tracking.configs.network import Nodes, Topics
from experiments.shared.agents_config import Agents
from experiments.shared.motor_layout import MotorLayout
from experiments.shared.observations import resolve_observation_names
from experiments.shared.viewer import VIEWER_AGENT_ID
from flowgames.agents.types import AgentsConfig
from flowgames.environment.state import FlowGamesEnvironmentState

# Dreamer observation parts in packing order.
OBSERVATION_PARTS: dict[str, tuple[int, ...]] = {
    "target_flow": (16, 16, 2),
    "flow": (16, 16, 2),
    "time": (1,),
    "tracking_reward": (1,),
}
DEFAULT_OBSERVATIONS = ("target_flow", "flow", "episode_time")
OBSERVATION_KEYS = {
    "target_flow": "target_flow",
    "flow": "flow",
    "episode_time": "time",
    "tracking_reward": "tracking_reward",
    "motor_speeds": Topics.MOTOR_SPEED,
    "previous_action": Topics.PREVIOUS_ACTION,
}


# Viewer panels over the signals of FlowTrackingTask.viewer_signals.
VIEWER_PANELS: list[dict[str, Any]] = [
    {
        "name": name,
        "unit": unit,
        "series": [
            {
                "label": label,
                "topic": Topics.VISION_FLOW_REFERENCE,
                "kind": "feedback",
                "index": index,
                "node": Nodes.VISION,
            }
            for label, index in series
        ],
    }
    for name, unit, series in (
        ("Top flow", "px/pair", (("target", 0), ("measured", 1))),
        ("Bottom flow", "px/pair", (("target", 2), ("measured", 3))),
        ("Tracking reward", "", (("reward", 4),)),
    )
]


def _leading(values: Any, count: int, *, zero: bool = False) -> np.ndarray:
    """Keep the first ``count`` values (the cylinders in the motor order)."""
    return (
        np.zeros(count, dtype=np.float32)
        if zero
        else np.asarray(values)[:count]
    )


@dataclass(frozen=True)
class FlowTrackingTask:
    """Alternate the display top target while the bottom keeps moving left."""

    targets: tuple[float, float] = (-2.0, 0.0)
    switch_period_s: float = 30.0
    bottom_target: float = -2.0
    episode_seconds: float = 60.0
    flow_scale: float = 4.0
    observations: tuple[str, ...] = DEFAULT_OBSERVATIONS
    zero_observations: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if len(self.targets) != 2 or not all(
            np.isfinite(v) for v in self.targets
        ):
            raise ValueError("Exactly two finite targets are required.")
        if self.targets[0] == self.targets[1] or not np.isfinite(
            self.bottom_target
        ):
            raise ValueError(
                "Targets must differ and bottom_target must be finite."
            )
        for value in (
            self.switch_period_s,
            self.episode_seconds,
            self.flow_scale,
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    "Period, episode length and flow scale must be positive."
                )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "FlowTrackingTask":
        """Build targets and select policy inputs from the experiment config."""
        names, zero = resolve_observation_names(
            {**config["agent"], "type": "dreamer"},
            config["max_steps_per_episode"],
            available=tuple(OBSERVATION_KEYS),
            defaults=DEFAULT_OBSERVATIONS,
        )
        tracking = config["flow_tracking"]
        return cls(
            tuple(tracking["targets"]),
            float(tracking["switch_period_s"]),
            float(tracking["bottom_target"]),
            float(tracking["episode_seconds"]),
            float(tracking["flow_scale"]),
            observations=names,
            zero_observations=zero,
        )

    def target_index(self, elapsed_s: float) -> int:
        """Switch targets on schedule, holding the final episode target."""
        if not np.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError(
                "Reference flow requires an active episode timestamp."
            )
        elapsed_s = min(elapsed_s, np.nextafter(self.episode_seconds, 0.0))
        return int(elapsed_s // self.switch_period_s) % 2

    def target_field(self, elapsed_s: float) -> np.ndarray:
        """Return the native grid; the display top is native rows 8:16."""
        field = np.zeros((16, 16, 2), dtype=np.float32)
        field[..., 0] = self.targets[self.target_index(elapsed_s)]
        field[:8, :, 0] = self.bottom_target
        return field

    @staticmethod
    def unpack(packet: np.ndarray) -> tuple[float, float, np.ndarray]:
        """Read [episode seconds, pair sequence], followed by 256 xy vectors."""
        packet = np.asarray(packet, dtype=np.float64)
        if packet.shape != (257, 2) or not np.isfinite(packet).all():
            raise ValueError(
                "Expected a finite (257,2) timestamped flow packet."
            )
        return (
            float(packet[0, 0]),
            float(packet[0, 1]),
            packet[1:].reshape(16, 16, 2),
        )

    def _scale(self, field: np.ndarray) -> np.ndarray:
        """Map [-flow_scale, flow_scale] to Dreamer's [0, 1] image range."""
        return np.clip((field / self.flow_scale + 1) / 2, 0, 1)

    @property
    def observation_parts(self) -> dict[str, tuple[int, ...]]:
        """Return the configured packet parts in packing order."""
        keys = {OBSERVATION_KEYS[name] for name in self.observations}
        return {
            key: shape
            for key, shape in OBSERVATION_PARTS.items()
            if key in keys
        }

    def observation(self, packet: np.ndarray) -> np.ndarray:
        """Pack scaled fields, normalized time and optional reward.

        Both fields share one fixed scale so they stay comparable.
        """
        elapsed, _, flow = self.unpack(packet)
        values = {
            "target_flow": self._scale(self.target_field(elapsed)).ravel(),
            "flow": self._scale(flow).ravel(),
            "time": [min(elapsed / self.episode_seconds, 1.0)],
        }
        if "tracking_reward" in self.observations:
            values["tracking_reward"] = [self.diagnostics(packet)["reward"]]
        zero = {OBSERVATION_KEYS[name] for name in self.zero_observations}
        parts = [
            np.zeros(int(np.prod(shape))) if key in zero else values[key]
            for key, shape in self.observation_parts.items()
        ]
        return np.concatenate(parts or [np.empty(0)]).astype(np.float32)

    def diagnostics(self, packet: np.ndarray) -> dict[str, float]:
        """Reduce the unnormalized field for reward and local inspection."""
        elapsed, sequence, flow = self.unpack(packet)
        errors = np.linalg.norm(flow - self.target_field(elapsed), axis=-1)
        error = float(errors.mean())
        normalized_error = error / abs(self.targets[1] - self.targets[0])
        return dict(
            elapsed_s=elapsed,
            pair_sequence=sequence,
            target=self.targets[self.target_index(elapsed)],
            target_index=self.target_index(elapsed),
            bottom_target=self.bottom_target,
            measured=float(flow[..., 0].mean()),
            top_measured=float(flow[8:, :, 0].mean()),
            bottom_measured=float(flow[:8, :, 0].mean()),
            top_error=float(errors[8:].mean()),
            bottom_error=float(errors[:8].mean()),
            error=error,
            normalized_error=normalized_error,
            reward=-normalized_error,
        )

    def viewer_signals(self, packet: np.ndarray) -> np.ndarray:
        """Return the top and bottom target and mean x-flow, and the reward."""
        d = self.diagnostics(packet)
        return np.asarray(
            [
                d["target"],
                d["top_measured"],
                d["bottom_target"],
                d["bottom_measured"],
                d["reward"],
            ],
            dtype=np.float32,
        )

    def __call__(self, state: FlowGamesEnvironmentState) -> float:
        """Score the physical field used to build the observation."""
        return self.diagnostics(
            state.latest_measurements[Topics.VISION_FLOW_REFERENCE]
        )["reward"]


def configure_tracking(
    task: FlowTrackingTask,
    processes: dict[str, Any],
    agents: AgentsConfig,
    layout: MotorLayout,
) -> AgentsConfig:
    """Select policy inputs and connect the tracking packet.

    Args:
        task: Physical target and observation definitions.
        processes: Native process configs, updated in place.
        agents: Existing single-agent wiring.
        layout: Three cylinders and fixed propeller baseline.

    Returns:
        Agent wiring with the configured observations and tracking packet.
    """
    if layout.n_cylinders != 3:
        raise ValueError("Tracking requires three cylinders.")
    vision = processes[Nodes.VISION]["config"]
    if (vision["flow_height"], vision["flow_width"]) != (16, 16):
        raise ValueError("Pinball tracking requires a 16x16 flow field.")
    vision["reference_flow"] = {
        "topic": Topics.VISION_FLOW_REFERENCE,
        "diagnostics": task.diagnostics,
    }
    wrapper = processes[Agents.AGENT_0]["config"]["env_wrapper_config"]
    shapes = dict(wrapper["obs_shapes"])
    shapes.pop(Topics.VISION_FLOW)
    shapes[Topics.MOTOR_SPEED] = (layout.n_cylinders,)
    selected_keys = {OBSERVATION_KEYS[name] for name in task.observations}
    shapes = {
        key: shape for key, shape in shapes.items() if key in selected_keys
    }
    parts = task.observation_parts
    if parts:
        shapes[Topics.VISION_FLOW_REFERENCE] = (
            sum(int(np.prod(shape)) for shape in parts.values()),
        )
    wrapper.update(
        obs_shapes=shapes,
        split_observation_keys=(
            {Topics.VISION_FLOW_REFERENCE: parts} if parts else {}
        ),
    )
    agent = agents.agents[Agents.AGENT_0]
    others = dict(agents.agents)
    if VIEWER_AGENT_ID in others:
        viewer = others[VIEWER_AGENT_ID]
        others[VIEWER_AGENT_ID] = viewer.update(
            obs_filters={
                **viewer.obs_filters,
                Topics.VISION_FLOW_REFERENCE: task.viewer_signals,
            }
        )
    return agents.update(
        agents={
            **others,
            Agents.AGENT_0: agent.update(
                obs_spec=[
                    {
                        **entry,
                        "topic": (
                            Topics.VISION_FLOW_REFERENCE
                            if entry["topic"] == Topics.VISION_FLOW
                            else entry["topic"]
                        ),
                    }
                    for entry in agent.obs_spec
                    if (
                        Topics.VISION_FLOW_REFERENCE
                        if entry["topic"] == Topics.VISION_FLOW
                        else entry["topic"]
                    )
                    in shapes
                ],
                obs_filters={
                    **agent.obs_filters,
                    Topics.MOTOR_SPEED: functools.partial(
                        _leading,
                        count=layout.n_cylinders,
                        zero="motor_speeds" in task.zero_observations,
                    ),
                    Topics.PREVIOUS_ACTION: functools.partial(
                        _leading,
                        count=layout.n_cylinders,
                        zero="previous_action" in task.zero_observations,
                    ),
                    Topics.VISION_FLOW_REFERENCE: task.observation,
                },
            ),
        }
    )

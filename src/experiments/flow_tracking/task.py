"""Track alternating spatial targets using a learned flow estimator."""

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments.flow_tracking.configs.network import Nodes, Topics
from experiments.shared.agents_config import Agents
from experiments.shared.motor_layout import MotorLayout
from experiments.shared.viewer import VIEWER_AGENT_ID
from flowgames.agents.types import AgentsConfig
from flowgames.environment.state import FlowGamesEnvironmentState

# Dreamer observation parts of the flow packet, in packing order. The packet
# is 2-D so the environment logs its statistics, not every value.
OBSERVATION_PARTS: dict[str, tuple[int, ...]] = {
    "target_flow": (16, 16, 2),
    "flow": (16, 16, 2),
    "time": (1,),
    "tracking_reward": (1,),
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


def _leading(values: Any, count: int) -> np.ndarray:
    """Keep the first ``count`` values (the cylinders in the motor order)."""
    return np.asarray(values)[:count]


@dataclass(frozen=True)
class FlowTrackingTask:
    """Alternate the display top target while the bottom keeps moving left."""

    targets: tuple[float, float] = (-2.0, 0.0)
    switch_period_s: float = 30.0
    bottom_target: float = -2.0
    episode_seconds: float = 60.0
    flow_scale: float = 4.0
    include_reward: bool = False
    include_motor_speeds: bool = False
    include_previous_action: bool = False

    def __post_init__(self) -> None:
        if len(self.targets) != 2 or not all(
            math.isfinite(v) for v in self.targets
        ):
            raise ValueError("Exactly two finite targets are required.")
        if self.targets[0] == self.targets[1] or not math.isfinite(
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
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "Period, episode length and flow scale must be positive."
                )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "FlowTrackingTask":
        """Build the task from its Hydra section."""
        return cls(
            tuple(config["targets"]),
            float(config["switch_period_s"]),
            float(config["bottom_target"]),
            float(config["episode_seconds"]),
            float(config["flow_scale"]),
            include_reward=config.get("include_reward", False),
            include_motor_speeds=config.get("include_motor_speeds", False),
            include_previous_action=config.get(
                "include_previous_action", False
            ),
        )

    def target_index(self, elapsed_s: float) -> int:
        """Switch targets on schedule, holding the final episode target."""
        if not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError(
                "Reference flow requires an active episode timestamp."
            )
        elapsed_s = min(elapsed_s, math.nextafter(self.episode_seconds, 0.0))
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
        parts = dict(OBSERVATION_PARTS)
        if not self.include_reward:
            parts.pop("tracking_reward")
        return parts

    @property
    def packet_shape(self) -> tuple[int, int]:
        """Keep packets 2-D, including when their value count is odd."""
        size = sum(
            int(np.prod(shape)) for shape in self.observation_parts.values()
        )
        columns = 2 if size % 2 == 0 else 1
        return (size // columns, columns)

    def observation(self, packet: np.ndarray) -> np.ndarray:
        """Pack scaled fields, normalized time and optional reward.

        Both fields share one fixed scale so they stay comparable.
        """
        elapsed, _, flow = self.unpack(packet)
        parts = [
            self._scale(self.target_field(elapsed)).ravel(),
            self._scale(flow).ravel(),
            [min(elapsed / self.episode_seconds, 1.0)],
        ]
        if self.include_reward:
            parts.append([self.diagnostics(packet)["reward"]])
        return (
            np.concatenate(parts).astype(np.float32).reshape(self.packet_shape)
        )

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
    """Swap the flow observation for the tracking packet, without torque.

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
    excluded_topics = {
        topic
        for topic, include in (
            (Topics.MOTOR_SPEED, task.include_motor_speeds),
            (Topics.PREVIOUS_ACTION, task.include_previous_action),
        )
        if not include
    }
    for topic in excluded_topics:
        shapes.pop(topic)
    shapes[Topics.VISION_FLOW_REFERENCE] = task.packet_shape
    wrapper.update(
        obs_shapes=shapes,
        split_observation_keys={
            Topics.VISION_FLOW_REFERENCE: task.observation_parts
        },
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
                    if entry["topic"] not in excluded_topics
                ],
                obs_filters={
                    **agent.obs_filters,
                    Topics.MOTOR_SPEED: functools.partial(
                        _leading, count=layout.n_cylinders
                    ),
                    Topics.VISION_FLOW_REFERENCE: task.observation,
                },
            ),
        }
    )

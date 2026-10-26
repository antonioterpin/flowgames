"""Square-wave tracking of spatial vector targets on a 16x16 flow grid."""

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.vision.normalization import normalize_flow


def flow_imbalance(flow: np.ndarray) -> float:
    """Leftward speed in display lower half minus display upper half.

    Fields use native camera coordinates; the website flips the vertical axis.
    Consequently this is mean(u[native rows 8:16]) - mean(u[rows 0:8]).
    It is a difference of half-area means, not a derivative or an image score.
    Vector units remain source-image pixels per short-pulse image pair.
    """
    flow = np.asarray(flow)
    if flow.shape != (16, 16, 2) or not np.isfinite(flow).all():
        raise ValueError("Flow tracking requires a finite (16,16,2) field.")
    return float(flow[8:, :, 0].mean() - flow[:8, :, 0].mean())


@dataclass(frozen=True)
class FlowTrackingTask:
    """Alternate horizontal targets; optionally keep the display bottom fixed."""

    targets: tuple[float, float]
    hold_seconds: float = 15.0
    reference_topic: str = "vision.flow_reference"
    bottom_target: float | None = None
    phase_durations_seconds: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.targets) != 2 or not all(math.isfinite(v) for v in self.targets):
            raise ValueError("Exactly two finite flow targets are required.")
        if self.targets[0] == self.targets[1]:
            raise ValueError("Flow targets must differ.")
        if not math.isfinite(self.hold_seconds) or self.hold_seconds <= 0:
            raise ValueError("hold_seconds must be positive and finite.")
        if self.bottom_target is not None and not math.isfinite(self.bottom_target):
            raise ValueError("bottom_target must be finite.")
        if self.phase_durations_seconds is not None and (
            not self.phase_durations_seconds
            or not all(math.isfinite(v) and v > 0 for v in self.phase_durations_seconds)
            or not math.isfinite(sum(self.phase_durations_seconds))
        ):
            raise ValueError("phase_durations_seconds must contain positive finite durations.")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FlowTrackingTask":
        """Build from the Hydra task section."""
        if config.get("waveform") != "square":
            raise ValueError("This experiment requires waveform=square.")
        return cls(tuple(float(v) for v in config["targets"]), float(config.get("hold_seconds", 15.0)),
                   bottom_target=(float(config["bottom_target"])
                                  if config.get("bottom_target") is not None else None),
                   phase_durations_seconds=(tuple(float(v) for v in config["phase_durations_seconds"])
                                            if config.get("phase_durations_seconds") is not None else None))

    def target_index(self, elapsed_s: float) -> int:
        """Switch by episode time; an explicit schedule holds its final target."""
        if not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("Reference flow has no active episode timestamp.")
        if self.phase_durations_seconds is not None:
            boundary = 0.0
            for index, duration in enumerate(self.phase_durations_seconds):
                boundary += duration
                if elapsed_s < boundary:
                    return index % 2
            return (len(self.phase_durations_seconds) - 1) % 2
        return int(elapsed_s // self.hold_seconds) % 2

    def target(self, elapsed_s: float) -> float:
        """Use episode time, never the nominal action count, for switching."""
        return self.targets[self.target_index(elapsed_s)]

    def target_field(self, elapsed_s: float) -> np.ndarray:
        """Native grid: display top is rows 8:16 after the camera's vertical flip.

        Display bottom (native rows 0:8) keeps moving left in both phases.
        Both targets have zero vertical velocity throughout.
        """
        field = np.zeros((16, 16, 2), dtype=np.float32)
        field[..., 0] = self.target(elapsed_s)
        if self.bottom_target is not None:
            field[:8, :, 0] = self.bottom_target
        return field

    @staticmethod
    def unpack(packet: np.ndarray) -> tuple[float, float, np.ndarray]:
        """257 rows of x/y values: [seconds, sequence], then 256 flow vectors.

        Keeping the transport array two-dimensional prevents generic scalar
        logging from expanding every vector component into its own event.
        """
        packet = np.asarray(packet)
        if packet.shape != (257, 2) or not np.isfinite(packet).all():
            raise ValueError("Expected a finite (257,2) reference-flow packet.")
        return float(packet[0, 0]), float(packet[0, 1]), packet[1:].reshape(16, 16, 2)

    def observation(self, packet: np.ndarray) -> np.ndarray:
        """Describe the target separately from the raw policy flow observation.

        Spatial tasks expose [display top u, display bottom u]; vertical
        target velocity is always zero. Legacy uniform tasks expose [u, v].
        """
        elapsed, _, _ = self.unpack(packet)
        return np.asarray([self.target(elapsed), self.bottom_target or 0.0], dtype=np.float32)

    def normalized_error_observation(self, packet: np.ndarray) -> np.ndarray:
        """Only tracking error: [delta min, delta max], then 256 xy errors.

        Each field is independently normalized across all 512 components.
        The two extrema differences remain in physical displacement units;
        shape differences lie in [-2, 2]. All entries use one reference packet,
        so its time, measured flow and target cannot come from different pairs.
        A 2D transport array avoids logging 514 independent scalar events.
        """
        elapsed, _, flow = self.unpack(packet)
        target_normalized, target_bounds = normalize_flow(self.target_field(elapsed))
        measured_normalized, measured_bounds = normalize_flow(flow)
        return np.concatenate([
            (target_bounds - measured_bounds)[None],
            (target_normalized - measured_normalized).reshape(256, 2),
        ]).astype(np.float32)

    def diagnostics(self, packet: np.ndarray) -> dict[str, float]:
        """Auditable scalar quantities for export and the website."""
        elapsed, sequence, flow = self.unpack(packet)
        target = self.target(elapsed)
        # Score every coarse-grid vector. Opposite motions cannot cancel to
        # satisfy the still target merely by producing zero mean velocity.
        measured = float(flow[..., 0].mean())
        errors = np.linalg.norm(flow - self.target_field(elapsed), axis=-1)
        error = float(errors.mean())
        normalized_error = error / abs(self.targets[1] - self.targets[0])
        spatial = (dict(bottom_target=self.bottom_target,
                        target_index=self.target_index(elapsed),
                        top_measured=float(flow[8:, :, 0].mean()),
                        bottom_measured=float(flow[:8, :, 0].mean()),
                        top_error=float(errors[8:].mean()),
                        bottom_error=float(errors[:8].mean()))
                   if self.bottom_target is not None else {})
        return dict(elapsed_s=elapsed, pair_sequence=sequence, target=target,
                    measured=measured, mean_v=float(flow[..., 1].mean()),
                    mean_speed=float(np.linalg.norm(flow, axis=-1).mean()),
                    error=error, normalized_error=normalized_error,
                    **spatial,
                    reward=-abs(normalized_error))

    def __call__(self, state: FlowGamesEnvironmentState) -> float:
        """Zero is perfect tracking; an endpoint-span error gives reward -1."""
        return self.diagnostics(state.latest_measurements[self.reference_topic])["reward"]

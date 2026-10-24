r"""Configurable image-based rewards for rl_quieting.

A reward is a fixed pipeline whose every stage is chosen by config:

.. code-block:: text

    flow (H, W, 2) -> quantity (H, W) -> region mask -> reduction -> scalar
    scalar -> sense / reference / scale -> reward

- **quantity** turns the flow into one value per grid cell (see
  :data:`QUANTITIES`): speed, kinetic energy, a velocity component,
  vorticity, enstrophy, or the fluctuation about the running mean flow.
- **region** keeps only the cells inside a union of boxes given in
  normalized ``(x0, y0, x1, y1)`` image coordinates (x along columns, y
  along rows, origin top-left), so the same region works at any flow
  resolution. No boxes means the whole image.
- **reduce** collapses the region to one number (see :data:`REDUCTIONS`).
- **sense** ``minimize`` negates the metric; ``maximize`` keeps it.
- **reference** ``baseline`` scores against the metric collected at
  reset (:func:`collect_flow_reference`), like drag_control's torque
  reference; ``normalize`` divides by it so the reward is a fraction.

With :math:`m` the metric, :math:`r` the reference (0 without one) and
:math:`s = -1` to minimize, :math:`+1` to maximize:

.. math::

    \text{reward} = \text{scale} \cdot s \cdot (m - r) / (|r| \text{ if
    normalize else } 1)

Adding a quantity or a reduction is one entry in its registry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState

__all__ = [
    "QUANTITIES",
    "REDUCTIONS",
    "FlowMetric",
    "FlowReward",
    "FlowRewardSpec",
    "Region",
    "collect_flow_reference",
]

# A quantity maps (flow, running mean flow or None) to one value per cell.
Quantity = Callable[[np.ndarray, np.ndarray | None], np.ndarray]

_EPS = 1e-12


def _magnitude(flow: np.ndarray, _: np.ndarray | None) -> np.ndarray:
    return np.hypot(flow[..., 0], flow[..., 1])


def _kinetic_energy(flow: np.ndarray, _: np.ndarray | None) -> np.ndarray:
    return 0.5 * (flow[..., 0] ** 2 + flow[..., 1] ** 2)


def _u(flow: np.ndarray, _: np.ndarray | None) -> np.ndarray:
    return flow[..., 0]


def _v(flow: np.ndarray, _: np.ndarray | None) -> np.ndarray:
    return flow[..., 1]


def _abs_u(flow: np.ndarray, _: np.ndarray | None) -> np.ndarray:
    return np.abs(flow[..., 0])


def _abs_v(flow: np.ndarray, _: np.ndarray | None) -> np.ndarray:
    return np.abs(flow[..., 1])


def _vorticity(flow: np.ndarray, _: np.ndarray | None) -> np.ndarray:
    # dv/dx - du/dy in grid-cell units; with y pointing down the image,
    # a clockwise-on-screen rotation is positive.
    du_dy = np.gradient(flow[..., 0], axis=0)
    dv_dx = np.gradient(flow[..., 1], axis=1)
    return dv_dx - du_dy


def _enstrophy(flow: np.ndarray, mean: np.ndarray | None) -> np.ndarray:
    return 0.5 * _vorticity(flow, mean) ** 2


def _fluctuation(flow: np.ndarray, mean: np.ndarray | None) -> np.ndarray:
    assert mean is not None, "fluctuation needs the running mean flow"
    return _magnitude(flow - mean, None)


def _turbulent_kinetic_energy(
    flow: np.ndarray, mean: np.ndarray | None
) -> np.ndarray:
    assert mean is not None, "TKE needs the running mean flow"
    return _kinetic_energy(flow - mean, None)


QUANTITIES: dict[str, Quantity] = {
    "magnitude": _magnitude,
    "kinetic_energy": _kinetic_energy,
    "u": _u,
    "v": _v,
    "abs_u": _abs_u,
    "abs_v": _abs_v,
    "vorticity": _vorticity,
    "enstrophy": _enstrophy,
    "fluctuation": _fluctuation,
    "turbulent_kinetic_energy": _turbulent_kinetic_energy,
}

# Quantities scored against the running mean flow (see FlowMetric).
TEMPORAL_QUANTITIES: frozenset[str] = frozenset(
    {"fluctuation", "turbulent_kinetic_energy"}
)

REDUCTIONS: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda values: float(np.mean(values)),
    "rms": lambda values: float(np.sqrt(np.mean(values**2))),
    "max": lambda values: float(np.max(values)),
    "median": lambda values: float(np.median(values)),
}


@dataclass(frozen=True)
class Region:
    """A union of normalized boxes over the flow field.

    Attributes:
        boxes: ``(x0, y0, x1, y1)`` boxes in ``[0, 1]``, x along columns
            and y along rows from the top-left corner. Empty selects the
            whole field.
    """

    boxes: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        """Reject boxes that are unordered or leave the unit square.

        Raises:
            ValueError: If a box is malformed.
        """
        for box in self.boxes:
            if len(box) != 4:
                raise ValueError(f"A region box needs 4 values, got {box}.")
            x0, y0, x1, y1 = box
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError(
                    f"Region box {box} must satisfy 0 <= x0 < x1 <= 1 and "
                    "0 <= y0 < y1 <= 1."
                )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> Region:
        """Build a region from its config section.

        Args:
            cfg: ``{"boxes": [[x0, y0, x1, y1], ...]}``, or ``None`` for
                the whole field.

        Returns:
            The region.
        """
        if not cfg:
            return cls()
        boxes = tuple(
            tuple(float(c) for c in box) for box in cfg.get("boxes") or ()
        )
        return cls(boxes=boxes)  # type: ignore[arg-type]

    def mask(self, shape: tuple[int, int]) -> np.ndarray:
        """The boolean mask of the region on an ``(H, W)`` grid.

        A box covers the cells whose centers fall inside it; a box smaller
        than a cell still covers the cell it falls in, so a region is never
        empty.

        Args:
            shape: The flow grid's ``(height, width)``.

        Returns:
            Boolean mask of shape ``shape``.
        """
        height, width = shape
        if not self.boxes:
            return np.ones(shape, dtype=bool)
        mask = np.zeros(shape, dtype=bool)
        for x0, y0, x1, y1 in self.boxes:
            r0, r1 = _cell_span(y0, y1, height)
            c0, c1 = _cell_span(x0, x1, width)
            mask[r0:r1, c0:c1] = True
        return mask


def _cell_span(lo: float, hi: float, n: int) -> tuple[int, int]:
    """Cells whose centers lie in ``[lo, hi)``, at least one.

    Args:
        lo: Normalized start.
        hi: Normalized end.
        n: Cell count along the axis.

    Returns:
        ``(start, stop)`` cell indices.
    """
    start = int(np.ceil(lo * n - 0.5))
    stop = int(np.ceil(hi * n - 0.5))
    if stop <= start:
        start = min(int(lo * n), n - 1)
        stop = start + 1
    return start, stop


@dataclass(frozen=True)
class FlowRewardSpec:
    """What an rl_quieting reward scores, as configured.

    Attributes:
        quantity: Per-cell quantity, a key of :data:`QUANTITIES`.
        reduce: Reduction over the region, a key of :data:`REDUCTIONS`.
        region: Cells scored.
        sense: ``minimize`` or ``maximize`` the metric.
        reference: ``none`` or ``baseline`` (collected at reset).
        normalize: Divide by the baseline (``baseline`` only).
        scale: Multiplies the final reward.
        fluctuation_alpha: Weight of the newest field in the running mean
            the temporal quantities are scored against; ``1 / alpha`` steps
            is roughly the averaging window.
    """

    quantity: str = "magnitude"
    reduce: str = "mean"
    region: Region = field(default_factory=Region)
    sense: Literal["minimize", "maximize"] = "minimize"
    reference: Literal["none", "baseline"] = "none"
    normalize: bool = False
    scale: float = 1.0
    fluctuation_alpha: float = 0.05

    def __post_init__(self) -> None:
        """Reject choices no registry knows.

        Raises:
            ValueError: If a choice is unknown or out of range.
        """
        if self.quantity not in QUANTITIES:
            raise ValueError(
                f"Unknown reward quantity '{self.quantity}'; expected one "
                f"of {sorted(QUANTITIES)}."
            )
        if self.reduce not in REDUCTIONS:
            raise ValueError(
                f"Unknown reward reduce '{self.reduce}'; expected one of "
                f"{sorted(REDUCTIONS)}."
            )
        if self.sense not in ("minimize", "maximize"):
            raise ValueError(
                f"Reward sense must be 'minimize' or 'maximize', got "
                f"'{self.sense}'."
            )
        if self.reference not in ("none", "baseline"):
            raise ValueError(
                f"Reward reference must be 'none' or 'baseline', got "
                f"'{self.reference}'."
            )
        if not 0.0 < self.fluctuation_alpha <= 1.0:
            raise ValueError(
                "Reward fluctuation_alpha must be in (0, 1], got "
                f"{self.fluctuation_alpha}."
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> FlowRewardSpec:
        """Build a spec from the experiment's ``reward`` section.

        Args:
            cfg: Mapping with any of the attribute names; ``region`` is a
                :meth:`Region.from_config` section.

        Returns:
            The validated spec.

        Raises:
            ValueError: If the section has a key the spec does not know.
        """
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(cfg) - known)
        if unknown:
            raise ValueError(
                f"Unknown reward config keys {unknown}; expected a subset "
                f"of {sorted(known)}."
            )
        values = dict(cfg)
        values["region"] = Region.from_config(values.get("region"))
        if "scale" in values:
            values["scale"] = float(values["scale"])
        if "fluctuation_alpha" in values:
            values["fluctuation_alpha"] = float(values["fluctuation_alpha"])
        if "normalize" in values:
            values["normalize"] = bool(values["normalize"])
        return cls(**values)


class FlowMetric:
    """The scalar a reward is built from: quantity, region, reduction.

    The temporal quantities keep an exponential running mean of the flow;
    :meth:`reset` forgets it, after which the next field defines the mean.
    """

    def __init__(self, spec: FlowRewardSpec) -> None:
        """Bind the metric to its spec.

        Args:
            spec: The reward spec supplying quantity, region and reduction.
        """
        self.spec = spec
        self._quantity = QUANTITIES[spec.quantity]
        self._reduce = REDUCTIONS[spec.reduce]
        self._temporal = spec.quantity in TEMPORAL_QUANTITIES
        self._masks: dict[tuple[int, int], np.ndarray] = {}
        self._mean: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the running mean flow."""
        self._mean = None

    def __call__(self, flow: Any) -> float:
        """Score one flow field.

        Args:
            flow: Flow field of shape ``(H, W, 2)``.

        Returns:
            The reduced metric over the region.

        Raises:
            ValueError: If ``flow`` is not an ``(H, W, 2)`` field.
        """
        flow = np.asarray(flow, dtype=np.float64)
        if flow.ndim != 3 or flow.shape[-1] != 2:
            raise ValueError(
                f"A flow field must have shape (H, W, 2), got {flow.shape}."
            )
        mean = None
        if self._temporal:
            mean = self._mean
            if mean is None or mean.shape != flow.shape:
                mean = flow.copy()
            alpha = self.spec.fluctuation_alpha
            # Scored against the mean before this field joins it.
            self._mean = (1.0 - alpha) * mean + alpha * flow
        values = self._quantity(flow, mean)
        grid = (flow.shape[0], flow.shape[1])
        mask = self._masks.get(grid)
        if mask is None:
            mask = self.spec.region.mask(grid)
            self._masks[grid] = mask
        return self._reduce(values[mask])


class FlowReward:
    """An env reward function scoring the latest flow on one topic.

    Called by the environment with its state once per agent step.
    """

    def __init__(
        self,
        spec: FlowRewardSpec,
        *,
        flow_topic: str,
        agent_id: str = "agent0",
        reference_key: str | None = None,
    ) -> None:
        """Bind the reward to its spec and topic.

        Args:
            spec: What to score.
            flow_topic: Measurement topic holding the flow field.
            agent_id: Agent whose step counter marks episode boundaries
                (the temporal quantities restart their mean on each).
            reference_key: ``state.extra`` key of the reset baseline;
                required when ``spec.reference`` is ``baseline``.

        Raises:
            ValueError: If a baseline reward has no ``reference_key``.
        """
        if spec.reference == "baseline" and reference_key is None:
            raise ValueError(
                "A 'baseline' reward needs the reference_key the reset "
                "collection writes."
            )
        self.spec = spec
        self.flow_topic = flow_topic
        self.agent_id = agent_id
        self.reference_key = reference_key
        self.metric = FlowMetric(spec)
        self._last_step = -1

    def __call__(self, state: FlowGamesEnvironmentState) -> float:
        """Score the state's latest flow.

        Args:
            state: Environment state with the flow measurement and, for a
                baseline reward, the reference in ``extra``.

        Returns:
            The reward; ``0.0`` while no flow has arrived.

        Raises:
            KeyError: If a baseline reward finds no reference.
        """
        agent = state.agents.get(self.agent_id)
        step = int(agent.n_steps) if agent is not None else 0
        if step < self._last_step:
            self.metric.reset()
        self._last_step = step

        flow = state.latest_measurements.get(self.flow_topic)
        if flow is None:
            return 0.0
        value = self.metric(flow)

        reference = 0.0
        if self.spec.reference == "baseline":
            assert self.reference_key is not None, "checked at construction"
            if self.reference_key not in state.extra:
                raise KeyError(
                    f"Reference key '{self.reference_key}' not found in "
                    f"state.extra. Available keys: {list(state.extra)}"
                )
            reference = float(state.extra[self.reference_key])

        delta = value - reference
        if self.spec.sense == "minimize":
            delta = -delta
        if self.spec.reference == "baseline" and self.spec.normalize:
            delta /= max(abs(reference), _EPS)
        return self.spec.scale * delta


def collect_flow_reference(
    state: FlowGamesEnvironmentState,
    msg: Any,
    *,
    metric: FlowMetric,
    output_key: str,
    n_samples: int,
    skip_samples: int = 0,
) -> tuple[FlowGamesEnvironmentState, dict[str, float]]:
    """Average the reward metric over the reset's flow samples.

    Called by the environment's ``data_collection`` reset step on each
    flow message. The first ``skip_samples`` prime the metric (a temporal
    quantity's running mean) without being averaged; the next
    ``n_samples`` are averaged into ``state.extra[output_key]`` and the
    reset is marked ready. The metric restarts at each reset.

    Args:
        state: Environment state.
        msg: One flow field ``(H, W, 2)``.
        metric: The metric to average (its own instance, not the
            reward's, so collection does not disturb the reward's mean).
        output_key: ``state.extra`` key for the reference.
        n_samples: Samples averaged.
        skip_samples: Leading samples scored but not averaged.

    Returns:
        The updated state and, once ready, ``{output_key: reference}``.
    """
    count_key = f"{output_key}_count"
    sum_key = f"{output_key}_sum"
    count = int(state.extra.get(count_key, 0))
    total = float(state.extra.get(sum_key, 0.0))
    if count == 0:
        metric.reset()

    value = metric(msg)
    count += 1
    if count > skip_samples:
        total += value

    if count >= skip_samples + n_samples:
        reference = total / n_samples
        state = state.update_extra(**{output_key: reference, "ready": True})
        state = state.remove_extra_keys([count_key, sum_key])
        return state, {output_key: float(reference)}

    state = state.update_extra(**{count_key: count, sum_key: total})
    return state, {}

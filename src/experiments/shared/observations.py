"""Observation selection and optional flow configuration for force control."""

from collections.abc import Mapping, Sequence
from typing import Any

from experiments.shared.node_configs import (
    load_vision_config,
    resolve_vision_config_demand,
)


def resolve_observation_names(
    agent: Mapping[str, Any],
    horizon: int,
    *,
    available: Sequence[str],
    defaults: Sequence[str],
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Validate additions, removals and masks without changing rewards."""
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
            not isinstance(name, str) or name not in available
            for name in values
        ):
            raise ValueError(
                f"agent.{field} must be a list drawn from {list(available)}."
            )
        changes.append(set(values))
    add, remove, zero = changes
    if add & remove:
        raise ValueError("Cannot add and remove the same observation.")
    selected = (set(defaults) | add) - remove
    if not selected:
        raise ValueError("Keep at least one observation, such as episode_time.")
    if not zero <= selected:
        raise ValueError("Only selected observations can be zeroed.")
    if (add or remove or zero) and agent["type"] not in {"ppo", "dreamer"}:
        raise ValueError(
            "Observation changes are supported by PPO and Dreamer."
        )
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon <= 0
    ):
        raise ValueError("max_steps_per_episode must be positive.")
    return tuple(name for name in available if name in selected), frozenset(
        zero
    )


def observation_vision_config(
    config: Mapping[str, Any],
    *,
    names: Sequence[str],
    zero: frozenset[str],
    image_topic: str,
    flow_topic: str,
) -> dict[str, Any] | None:
    """Resolve flow shape even when a mask removes the need for a camera."""
    if "flow" not in names:
        return None
    vision = load_vision_config(
        estimator=str(config["agent"].get("estimator", "dis_jax")),
        image_topic=image_topic,
        flow_topic=flow_topic,
        overrides=config.get("vision"),
    )
    if "flow" not in zero:
        vision, _ = resolve_vision_config_demand(vision, flow_required=True)
    return vision

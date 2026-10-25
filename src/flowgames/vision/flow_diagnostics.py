"""Validation for optional companion arrays published with each flow field."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from flowgym.flow.diagnostics import (
    flow_pair_diagnostics,
    particle_support_mask,
)


def validate_flow_diagnostics(
    settings: dict[str, Any],
    *,
    flow_published: bool,
    topics: Mapping[str, Any],
) -> None:
    """Validate opt-in diagnostics without constructing estimators or hardware.

    Args:
        settings: The camera's flow_diagnostics configuration.
        flow_published: Whether the flow stream is published.
        topics: Topics declared for this camera node in the network.

    Raises:
        ValueError: If settings or topic wiring are invalid.
    """
    if not isinstance(settings, dict):
        raise ValueError("flow_diagnostics must be a dictionary.")
    unknown = set(settings) - {
        "density_topic",
        "correlation_topic",
        "support",
        "correlation",
    }
    if unknown:
        raise ValueError(f"Unknown flow_diagnostics keys: {sorted(unknown)}")
    for group, allowed in (
        ("support", {"threshold", "sigma", "border"}),
        ("correlation", {"window_size", "min_variance"}),
    ):
        parameters = settings.get(group, {})
        if not isinstance(parameters, dict) or set(parameters) - allowed:
            raise ValueError(f"Invalid flow_diagnostics.{group} parameters.")
    enabled = False
    for key in ("density_topic", "correlation_topic"):
        if key not in settings:
            continue
        topic = settings[key]
        if not isinstance(topic, str) or not topic:
            raise ValueError(
                f"flow_diagnostics.{key} must be a nonempty string."
            )
        if not flow_published:
            raise ValueError("Flow diagnostics require flow publication.")
        if topic not in topics:
            raise ValueError(
                f"Diagnostic topic {topic!r} is missing from network "
                "publishers."
            )
        enabled = True
    if not enabled:
        return
    # The shared utilities own numerical parameter validation. Tiny synthetic
    # inputs exercise it once at startup, before any hardware is initialized.
    image = np.zeros((1, 1), dtype=np.float32)
    if "density_topic" in settings:
        particle_support_mask(image, image, **settings.get("support", {}))
    if "correlation_topic" in settings:
        flow_pair_diagnostics(
            image, image, np.zeros((1, 1, 2)), **settings.get("correlation", {})
        )

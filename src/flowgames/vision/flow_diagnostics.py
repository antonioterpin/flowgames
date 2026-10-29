"""Validation for optional companion arrays published with each flow field."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from flowgym.flow.diagnostics import (
    flow_pair_diagnostics,
    particle_support_mask,
)


def _validate_scalars(settings: dict[str, Any]) -> None:
    """Check the numeric parameters, which the jitted flowgym utilities skip.

    Args:
        settings: The camera's flow_diagnostics configuration.

    Raises:
        ValueError: If a numeric parameter is out of range.
    """
    support = settings.get("support", {})
    correlation = settings.get("correlation", {})
    for group, name, value in (
        ("support", "threshold", support.get("threshold", 0.0)),
        ("support", "sigma", support.get("sigma", 0.0)),
        ("correlation", "min_variance", correlation.get("min_variance", 1.0)),
    ):
        if not math.isfinite(value):
            raise ValueError(f"flow_diagnostics.{group}.{name} must be finite.")
    if support.get("sigma", 0) < 0:
        raise ValueError("flow_diagnostics.support.sigma must be >= 0.")
    border = support.get("border", 0)
    if not isinstance(border, int) or isinstance(border, bool) or border < 0:
        raise ValueError(
            "flow_diagnostics.support.border must be a nonnegative integer."
        )
    window_size = correlation.get("window_size", 15)
    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size % 2 != 1
        or window_size < 1
    ):
        raise ValueError(
            "flow_diagnostics.correlation.window_size must be a positive "
            "odd integer."
        )
    if correlation.get("min_variance", 1.0) <= 0:
        raise ValueError(
            "flow_diagnostics.correlation.min_variance must be positive."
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
    _validate_scalars(settings)
    # Tiny synthetic inputs then check the keyword names once at startup,
    # before any hardware is initialized.
    image = np.zeros((1, 1), dtype=np.float32)
    if "density_topic" in settings:
        particle_support_mask(image, image, **settings.get("support", {}))
    if "correlation_topic" in settings:
        flow_pair_diagnostics(
            image, image, np.zeros((1, 1, 2)), **settings.get("correlation", {})
        )

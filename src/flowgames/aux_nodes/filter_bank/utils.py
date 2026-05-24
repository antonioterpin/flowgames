"""Utilities for filter bank launcher validation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tinyros import TinyNetworkConfig

REQUIRED_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "name": str,
    "info_topic": str,
    "output_topic": str,
    "first_episode_number": int,
}

OPTIONAL_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "sampling_hz": (float, int),
    "publish": bool,
    "log": bool,
}


def input_checks(
    config: dict[str, Any],
    network_config: TinyNetworkConfig,
    filter_fn_factory: Callable[[], Any],
) -> None:
    """Validate filter-bank launcher inputs."""
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    wrong_type = [
        k
        for k in REQUIRED_CONFIG_KEYS
        if not isinstance(config[k], REQUIRED_CONFIG_KEYS[k])
    ]
    if wrong_type:
        wrong_type_details = [
            (k, type(config[k]), REQUIRED_CONFIG_KEYS[k]) for k in wrong_type
        ]
        raise TypeError(f"Config keys with wrong types: {wrong_type_details}")

    wrong_optional_type = [
        k
        for k in OPTIONAL_CONFIG_KEYS
        if k in config and not isinstance(config[k], OPTIONAL_CONFIG_KEYS[k])
    ]
    if wrong_optional_type:
        wrong_optional_details = [
            (k, type(config[k]), OPTIONAL_CONFIG_KEYS[k])
            for k in wrong_optional_type
        ]
        raise TypeError(
            f"Optional config keys with wrong types: {wrong_optional_details}"
        )

    name = str(config["name"])
    sampling_hz = float(config.get("sampling_hz", 0.0))
    if sampling_hz < 0.0:
        raise ValueError("sampling_hz must be >= 0.0 when provided")

    pubs = network_config.get_publishers_for_node(name)
    output_topic = str(config["output_topic"])
    if output_topic not in pubs:
        raise ValueError(
            f"output_topic '{output_topic}' is not configured as a publisher "
            f"for node '{name}'."
        )

    info_topic = str(config["info_topic"])
    if info_topic not in pubs:
        raise ValueError(
            f"info_topic '{info_topic}' is not configured as a publisher "
            f"for node '{name}'."
        )

    if not callable(filter_fn_factory):
        raise ValueError("filter_fn_factory must be callable.")

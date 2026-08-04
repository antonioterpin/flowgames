"""Utils for the sim water channel."""

import math
from typing import Any

from tinyros import TinyNetworkConfig

from flowgames.sim_water_channel.channel import UpdateStateFn

REQUIRED_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "name": str,
    "cmd_topic": str,
    "info_topic": str,
    "sensor_publish_hz": dict,
}

OPTIONAL_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "first_episode_number": int,
    "state_update_config": dict,
}


def input_checks(
    config: dict[str, Any],
    network_config: TinyNetworkConfig,
    update_state_fn: UpdateStateFn,
) -> None:
    """Validate launcher+node config early to avoid runtime raises.

    Performs comprehensive validation including:
    - Type checking:
        config is dict, network_config is TinyNetworkConfig,
        update_state_fn is callable
    - Required keys:
        name, cmd_topic, info_topic, sensor_publish_hz must be present
    - Type validation: all keys must have correct types
    - Non-empty constraints: strings and dicts must not be empty
    - Value ranges: sensor publish rates must be positive
    - Network validation: node must exist in network_config
    - Topic validation: at least 1 actuator and 1 sensor topic must exist
    - Consistency: sensor_publish_hz must exactly match sensor topic names

    The checks are split into focused helpers (argument types, config-key
    types, field values, network topics) so each stays readable and small.

    Args:
        config:
            User config dict with required keys (name, cmd_topic, info_topic,
            sensor_publish_hz) and optional keys
            (state_update_config, first_episode_number).
        network_config: TinyROS network config.
        update_state_fn: Function to update the channel state.

    Raises:
        ValueError:
        If any validation fails (missing keys, invalid values, empty lists)
        TypeError: If any config key has wrong type
    """
    _check_argument_types(config, network_config, update_state_fn)
    _check_config_key_types(config)

    name = str(config["name"])
    cmd_topic = str(config["cmd_topic"])
    info_topic = str(config["info_topic"])
    sensor_publish_hz = dict(config["sensor_publish_hz"])
    state_update_config = dict(config.get("state_update_config", {}))
    first_episode_number = int(config.get("first_episode_number", 0))

    _check_field_values(
        name,
        cmd_topic,
        info_topic,
        first_episode_number,
        sensor_publish_hz,
        state_update_config,
    )
    _check_network_topics(
        name, cmd_topic, info_topic, sensor_publish_hz, network_config
    )


def _check_argument_types(
    config: Any,
    network_config: Any,
    update_state_fn: Any,
) -> None:
    """Validate the types of the arguments passed to ``input_checks``."""
    if not isinstance(config, dict):
        raise ValueError("config must be a dict[str, Any].")
    if not isinstance(network_config, TinyNetworkConfig):
        raise ValueError("network_config must be a TinyNetworkConfig instance.")
    if not callable(update_state_fn):
        raise ValueError("update_state_fn must be a callable function.")


def _check_config_key_types(config: dict[str, Any]) -> None:
    """Validate required keys exist and required/optional keys are typed."""
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"config is missing required keys: {missing}")

    wrong_type = [
        k
        for k in REQUIRED_CONFIG_KEYS
        if not isinstance(config[k], REQUIRED_CONFIG_KEYS[k])
    ]
    if wrong_type:
        wrong_type_details = [
            (k, type(config[k]), REQUIRED_CONFIG_KEYS[k]) for k in wrong_type
        ]
        raise TypeError(f"config keys with wrong types: {wrong_type_details}")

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
            f"optional config keys with wrong types: {wrong_optional_details}"
        )


def _check_field_values(
    name: str,
    cmd_topic: str,
    info_topic: str,
    first_episode_number: int,
    sensor_publish_hz: dict[str, Any],
    state_update_config: dict[str, Any],
) -> None:
    """Validate names, episode number, and periodic schedule rates."""
    if not name:
        raise ValueError("'name' must be a non-empty string.")
    if not cmd_topic:
        raise ValueError("'cmd_topic' must be a non-empty string.")
    if not info_topic:
        raise ValueError("'info_topic' must be a non-empty string.")
    if first_episode_number < 0:
        raise ValueError(
            "'first_episode_number' must be a non-negative integer."
        )
    if not sensor_publish_hz:
        raise ValueError(
            "'sensor_publish_hz' must be a non-empty dict[str, float] "
            "mapping topic -> publish rate (Hz)."
        )
    for topic, hz in sensor_publish_hz.items():
        if not isinstance(topic, str) or not topic:
            raise ValueError(
                "sensor_publish_hz keys must be non-empty strings (topics)."
            )
        if (
            isinstance(hz, bool)
            or not isinstance(hz, (int, float))
            or not math.isfinite(float(hz))
            or float(hz) <= 0
        ):
            raise ValueError(
                f"sensor_publish_hz['{topic}'] must be a positive finite "
                "number (Hz)."
            )
    update_hz = state_update_config.get("update_hz")
    if update_hz is not None and (
        isinstance(update_hz, bool)
        or not isinstance(update_hz, (int, float))
        or not math.isfinite(float(update_hz))
        or float(update_hz) <= 0
    ):
        raise ValueError(
            "state_update_config['update_hz'] must be a positive finite "
            "number (Hz)."
        )


def _check_network_topics(
    name: str,
    cmd_topic: str,
    info_topic: str,
    sensor_publish_hz: dict[str, Any],
    network_config: TinyNetworkConfig,
) -> None:
    """Validate the node's topics against the network configuration."""
    if name not in network_config.nodes:
        raise ValueError(f"'name' '{name}' not found in network_config nodes.")

    subs = network_config.get_subscribers_for_node(name)
    pubs = network_config.get_publishers_for_node(name)

    if not pubs:
        raise ValueError(
            f"Node '{name}' does not publish any topics "
            "according to network_config."
        )
    if not subs:
        raise ValueError(
            f"Node '{name}' does not subscribe to any topics "
            "according to network_config."
        )

    if cmd_topic not in subs:
        raise ValueError(
            f"'cmd_topic' '{cmd_topic}' not found in subscribers "
            f"for node '{name}'. Subscribers: {list(subs.keys())}"
        )
    if info_topic not in pubs:
        raise ValueError(
            f"'info_topic' '{info_topic}' not found in publishers "
            f"for node '{name}'. Publishers: {list(pubs.keys())}"
        )

    actuator_topics = [t for t in subs.keys() if t != cmd_topic]
    sensor_topics = [t for t in pubs.keys() if t != info_topic]

    if not actuator_topics:
        raise ValueError(
            f"Node '{name}' has no actuator topics "
            f"(only cmd_topic '{cmd_topic}'). "
            "At least one actuator topic is required."
        )
    if not sensor_topics:
        raise ValueError(
            f"Node '{name}' has no sensor topics "
            f"(only info_topic '{info_topic}'). "
            "At least one sensor topic is required."
        )

    for topic in sensor_topics:
        if topic not in sensor_publish_hz:
            raise ValueError(
                f"sensor_publish_hz is missing sensor topic '{topic}' "
                f"published by node '{name}'. "
                f"Sensor topics: {sensor_topics}"
            )

    unknown_topics = [
        t for t in sensor_publish_hz.keys() if t not in sensor_topics
    ]
    if unknown_topics:
        raise ValueError(
            "sensor_publish_hz contains topics not published by "
            f"node '{name}': {unknown_topics}. "
            f"Sensor topics: {sensor_topics}"
        )

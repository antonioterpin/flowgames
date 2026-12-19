"""Tests for the sim water channel launcher/node input validator.

Verifies that ``input_checks`` rejects every malformed input it guards
against: argument types, required/optional config-key presence and
types, field values (non-empty strings, episode number, publish rates),
and the network-topology checks (node membership, publisher/subscriber
presence, cmd/info topics, actuator/sensor topics, and consistency of
``sensor_publish_hz`` with the published sensor topics).
"""

from typing import Any

import pytest
from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

from flowgames.sim_water_channel.utils import input_checks

NODE = "channel"
CMD_TOPIC = "channel.cmd"
INFO_TOPIC = "channel.info"
ACT_TOPIC = "channel.act"
SENSOR_TOPIC = "channel.sensor1"


def _valid_config() -> dict[str, Any]:
    """Return a fully valid sim water channel config."""
    return {
        "name": NODE,
        "cmd_topic": CMD_TOPIC,
        "info_topic": INFO_TOPIC,
        "sensor_publish_hz": {SENSOR_TOPIC: 50.0},
    }


def _network(
    *,
    subscribed_topics: tuple[str, ...] = (CMD_TOPIC, ACT_TOPIC),
    published_topics: tuple[str, ...] = (INFO_TOPIC, SENSOR_TOPIC),
) -> TinyNetworkConfig:
    """Build a network where NODE subscribes/publishes the given topics."""
    connections: dict[str, dict[str, tuple[TinySubscription, ...]]] = {}
    if subscribed_topics:
        connections["env"] = {
            topic: (TinySubscription(actor=NODE, cb_name="on_msg"),)
            for topic in subscribed_topics
        }
    if published_topics:
        connections[NODE] = {
            topic: (TinySubscription(actor="env", cb_name="on_msg"),)
            for topic in published_topics
        }
    return TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            NODE: TinyNodeDescription(port=5556, host="localhost"),
        },
        connections=connections,
    )


def _noop_update_state(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stand-in for the channel state update function."""
    return sensor_values, state_values


# ──────────────────────────────────────────────────────────────────────
# Argument types
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("config", [123, [], (), None, "path.yaml"])
def test_input_checks_rejects_non_dict_config(config: object) -> None:
    """input_checks rejects a config that is not a dict."""
    with pytest.raises(ValueError, match=r"config must be a dict"):
        input_checks(
            config,  # type: ignore[arg-type]
            _network(),
            _noop_update_state,
        )


@pytest.mark.parametrize(
    "network_config", [123, [], None, {"nodes": {}, "connections": {}}]
)
def test_input_checks_rejects_invalid_network_config(
    network_config: object,
) -> None:
    """input_checks rejects a network_config that is not TinyNetworkConfig."""
    with pytest.raises(
        ValueError,
        match=r"network_config must be a TinyNetworkConfig instance",
    ):
        input_checks(
            _valid_config(),
            network_config,  # type: ignore[arg-type]
            _noop_update_state,
        )


@pytest.mark.parametrize("update_state_fn", [123, "fn", None, []])
def test_input_checks_rejects_non_callable_update_state_fn(
    update_state_fn: object,
) -> None:
    """input_checks rejects a non-callable update_state_fn."""
    with pytest.raises(
        ValueError, match=r"update_state_fn must be a callable function"
    ):
        input_checks(
            _valid_config(),
            _network(),
            update_state_fn,  # type: ignore[arg-type]
        )


# ──────────────────────────────────────────────────────────────────────
# Config keys: presence and types
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "missing_key", ["name", "cmd_topic", "info_topic", "sensor_publish_hz"]
)
def test_input_checks_rejects_missing_required_keys(missing_key: str) -> None:
    """input_checks rejects a config missing any required key."""
    config = _valid_config()
    config.pop(missing_key)

    with pytest.raises(
        ValueError, match=r"config is missing required keys"
    ) as excinfo:
        input_checks(config, _network(), _noop_update_state)

    assert missing_key in str(excinfo.value), (
        f"Error message should name the missing key '{missing_key}', "
        f"got: {excinfo.value}"
    )


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("name", 123),
        ("cmd_topic", ["channel.cmd"]),
        ("info_topic", None),
        ("sensor_publish_hz", "50.0"),
    ],
)
def test_input_checks_rejects_wrong_required_key_types(
    key: str, bad_value: object
) -> None:
    """input_checks rejects wrong types for required config keys."""
    config = _valid_config()
    config[key] = bad_value

    with pytest.raises(TypeError, match=r"config keys with wrong types"):
        input_checks(config, _network(), _noop_update_state)


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("first_episode_number", "0"),
        ("first_episode_number", 1.5),
        ("state_update_config", "not_a_dict"),
        ("state_update_config", 42),
    ],
)
def test_input_checks_rejects_wrong_optional_key_types(
    key: str, bad_value: object
) -> None:
    """input_checks rejects wrong types for optional config keys."""
    config = _valid_config()
    config[key] = bad_value

    with pytest.raises(
        TypeError, match=r"optional config keys with wrong types"
    ):
        input_checks(config, _network(), _noop_update_state)


# ──────────────────────────────────────────────────────────────────────
# Field values
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("key", "match"),
    [
        ("name", r"'name' must be a non-empty string"),
        ("cmd_topic", r"'cmd_topic' must be a non-empty string"),
        ("info_topic", r"'info_topic' must be a non-empty string"),
    ],
)
def test_input_checks_rejects_empty_string_fields(key: str, match: str) -> None:
    """input_checks rejects empty strings for name/cmd_topic/info_topic."""
    config = _valid_config()
    config[key] = ""

    with pytest.raises(ValueError, match=match):
        input_checks(config, _network(), _noop_update_state)


def test_input_checks_rejects_negative_first_episode_number() -> None:
    """input_checks rejects a negative first_episode_number."""
    config = _valid_config()
    config["first_episode_number"] = -1

    with pytest.raises(
        ValueError,
        match=r"'first_episode_number' must be a non-negative integer",
    ):
        input_checks(config, _network(), _noop_update_state)


def test_input_checks_rejects_empty_sensor_publish_hz() -> None:
    """input_checks rejects an empty sensor_publish_hz dict."""
    config = _valid_config()
    config["sensor_publish_hz"] = {}

    with pytest.raises(
        ValueError, match=r"'sensor_publish_hz' must be a non-empty dict"
    ):
        input_checks(config, _network(), _noop_update_state)


@pytest.mark.parametrize("bad_key", ["", 123, None])
def test_input_checks_rejects_bad_sensor_publish_hz_keys(
    bad_key: object,
) -> None:
    """input_checks rejects sensor_publish_hz keys not non-empty strings."""
    config = _valid_config()
    config["sensor_publish_hz"] = {bad_key: 50.0}

    with pytest.raises(
        ValueError,
        match=r"sensor_publish_hz keys must be non-empty strings",
    ):
        input_checks(config, _network(), _noop_update_state)


@pytest.mark.parametrize(
    "bad_hz", [0, -5.0, "fast", None, float("nan"), float("inf"), True]
)
def test_input_checks_rejects_non_positive_sensor_publish_hz(
    bad_hz: object,
) -> None:
    """input_checks rejects non-positive or non-numeric publish rates."""
    config = _valid_config()
    config["sensor_publish_hz"] = {SENSOR_TOPIC: bad_hz}

    with pytest.raises(
        ValueError,
        match=rf"sensor_publish_hz\['{SENSOR_TOPIC}'\] must be a positive",
    ):
        input_checks(config, _network(), _noop_update_state)


@pytest.mark.parametrize("bad_hz", [0, -5.0, float("nan"), float("inf"), True])
def test_input_checks_rejects_invalid_state_update_hz(
    bad_hz: object,
) -> None:
    """input_checks rejects an invalid independent physics rate."""
    config = _valid_config()
    config["state_update_config"] = {"update_hz": bad_hz}

    with pytest.raises(
        ValueError,
        match=r"state_update_config\['update_hz'\] must be a positive finite",
    ):
        input_checks(config, _network(), _noop_update_state)


# ──────────────────────────────────────────────────────────────────────
# Network topology
# ──────────────────────────────────────────────────────────────────────


def test_input_checks_rejects_node_not_in_network() -> None:
    """input_checks rejects a node name absent from network_config.nodes."""
    config = _valid_config()
    config["name"] = "ghost"

    with pytest.raises(
        ValueError, match=r"'name' 'ghost' not found in network_config nodes"
    ):
        input_checks(config, _network(), _noop_update_state)


def test_input_checks_rejects_node_with_no_published_topics() -> None:
    """input_checks rejects a node that publishes no topics at all."""
    network = _network(published_topics=())

    with pytest.raises(
        ValueError, match=rf"Node '{NODE}' does not publish any topics"
    ):
        input_checks(_valid_config(), network, _noop_update_state)


def test_input_checks_rejects_node_with_no_subscribed_topics() -> None:
    """input_checks rejects a node that subscribes to no topics at all."""
    network = _network(subscribed_topics=())

    with pytest.raises(
        ValueError,
        match=rf"Node '{NODE}' does not subscribe to any topics",
    ):
        input_checks(_valid_config(), network, _noop_update_state)


def test_input_checks_rejects_cmd_topic_not_subscribed() -> None:
    """input_checks rejects a cmd_topic the node does not subscribe to."""
    network = _network(subscribed_topics=(ACT_TOPIC,))

    with pytest.raises(
        ValueError,
        match=rf"'cmd_topic' '{CMD_TOPIC}' not found in subscribers",
    ):
        input_checks(_valid_config(), network, _noop_update_state)


def test_input_checks_rejects_info_topic_not_published() -> None:
    """input_checks rejects an info_topic the node does not publish."""
    network = _network(published_topics=(SENSOR_TOPIC,))

    with pytest.raises(
        ValueError,
        match=rf"'info_topic' '{INFO_TOPIC}' not found in publishers",
    ):
        input_checks(_valid_config(), network, _noop_update_state)


def test_input_checks_rejects_missing_actuator_topics() -> None:
    """input_checks rejects a node whose only subscription is cmd_topic."""
    network = _network(subscribed_topics=(CMD_TOPIC,))

    with pytest.raises(
        ValueError, match=rf"Node '{NODE}' has no actuator topics"
    ):
        input_checks(_valid_config(), network, _noop_update_state)


def test_input_checks_rejects_missing_sensor_topics() -> None:
    """input_checks rejects a node whose only publication is info_topic."""
    network = _network(published_topics=(INFO_TOPIC,))

    with pytest.raises(
        ValueError, match=rf"Node '{NODE}' has no sensor topics"
    ):
        input_checks(_valid_config(), network, _noop_update_state)


def test_input_checks_rejects_sensor_topic_missing_from_publish_hz() -> None:
    """input_checks rejects a published sensor topic with no publish rate."""
    network = _network(
        published_topics=(INFO_TOPIC, SENSOR_TOPIC, "channel.sensor2")
    )

    with pytest.raises(
        ValueError,
        match=r"sensor_publish_hz is missing sensor topic 'channel\.sensor2'",
    ):
        input_checks(_valid_config(), network, _noop_update_state)


def test_input_checks_rejects_unknown_topics_in_publish_hz() -> None:
    """input_checks rejects publish rates for topics the node never emits."""
    config = _valid_config()
    config["sensor_publish_hz"] = {SENSOR_TOPIC: 50.0, "channel.bogus": 10.0}

    with pytest.raises(
        ValueError,
        match=r"sensor_publish_hz contains topics not published",
    ):
        input_checks(config, _network(), _noop_update_state)


# ──────────────────────────────────────────────────────────────────────
# Happy path
# ──────────────────────────────────────────────────────────────────────


def test_input_checks_accepts_valid_configuration() -> None:
    """input_checks accepts a fully valid config, network, and callable."""
    config = _valid_config()
    config["first_episode_number"] = 3
    config["state_update_config"] = {"dt": 0.01}

    result = input_checks(config, _network(), _noop_update_state)

    assert result is None, (
        "input_checks should return None (raise nothing) for a valid "
        f"configuration, got {result!r}."
    )

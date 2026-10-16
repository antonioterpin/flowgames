"""Tests for ``LoadCellConfig`` validation.

``LoadCellConfig`` is the load cell node's config, read from YAML: the
node's name and topics, the driver's arguments, the filter chain and the
startup tare. A bad value must fail when the config is built, before any
process starts, so a typo'd bitrate or node address never reaches the bus.
"""

import math
from typing import Any

import goggles as gg
import pytest
from flowgames.loadcell.load_cell import LoadCellConfig

from flowgames.can import CanBitrate


def test_the_defaults_fit_the_setup() -> None:
    """Node 108 on channel 0 at 1 Mbit/s, no filter, tare at startup."""
    config = LoadCellConfig.from_config({})

    assert config.node == 108, f"The load cell is node 108, got {config.node}"
    assert (
        config.channel == 0
    ), f"The setup uses channel 0, got {config.channel}"
    assert (
        config.bitrate is CanBitrate.RATE_1M
    ), f"The joints' bus runs at 1 Mbit/s, got {config.bitrate}"
    assert config.filter_configs == [], "No filter unless the YAML asks for one"
    assert config.tare_at_startup is True, "A run tares at startup by default"
    assert (
        config.stale_after_s,
        config.reply_timeout_s,
        config.tare_settle_s,
        config.startup_timeout_s,
        config.max_hold_s,
    ) == (0.1, 1.0, 2.0, 2.0, 1.0), "The driver's times default as designed"


def test_yaml_strings_and_dicts_are_coerced() -> None:
    """A YAML bitrate string and filter dicts become their typed values."""
    config = LoadCellConfig.from_config(
        {
            "bitrate": "500K",
            "filter_configs": [
                {"type": "AverageFilter", "parameters": {"window_size": 3}}
            ],
        }
    )

    assert (
        config.bitrate is CanBitrate.RATE_500K
    ), f"'500K' must become CanBitrate.RATE_500K, got {config.bitrate!r}"
    assert config.filter_configs == [
        gg.filters.FilterConfig("AverageFilter", {"window_size": 3})
    ], f"Filter dicts must become FilterConfigs, got {config.filter_configs}"


@pytest.mark.parametrize("bitrate", ["2M", "100K", "50K"])
def test_a_bitrate_the_load_cell_lacks_is_refused(bitrate: str) -> None:
    """The node runs at 125k, 250k, 500k or 1M only."""
    with pytest.raises(ValueError, match="bitrate"):
        LoadCellConfig.from_config({"bitrate": bitrate})


@pytest.mark.parametrize("channel", [-1, True, "0", 0.5])
def test_a_channel_must_be_a_channel_index(channel: Any) -> None:
    """A Kvaser channel index is a non-negative integer."""
    with pytest.raises(ValueError, match="channel"):
        LoadCellConfig.from_config({"channel": channel})


@pytest.mark.parametrize("node", [-1, 255, 256, "108", True])
def test_a_node_must_be_one_byte_and_not_broadcast(node: Any) -> None:
    """0xFF is the broadcast address, never one node's."""
    with pytest.raises(ValueError, match="node"):
        LoadCellConfig.from_config({"node": node})


@pytest.mark.parametrize(
    "field",
    [
        "startup_timeout_s",
        "stale_after_s",
        "reply_timeout_s",
        "tare_settle_s",
        "max_hold_s",
    ],
)
@pytest.mark.parametrize("value", [0, -1.0, math.nan, math.inf, "1", True])
def test_every_time_must_be_positive_and_finite(field: str, value: Any) -> None:
    """A zero, negative, infinite or non-number time is refused."""
    with pytest.raises(ValueError, match=field):
        LoadCellConfig.from_config({field: value})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": ""}, "name"),
        ({"info_topic": ""}, "info_topic"),
        ({"first_episode_number": -1}, "first_episode_number"),
        ({"tare_at_startup": "yes"}, "tare_at_startup"),
    ],
    ids=["empty-name", "empty-info-topic", "negative-episode", "string-flag"],
)
def test_the_node_fields_are_checked(
    overrides: dict[str, Any], message: str
) -> None:
    """The node's own fields are validated like the torque sensor's."""
    with pytest.raises(ValueError, match=message):
        LoadCellConfig.from_config(overrides)

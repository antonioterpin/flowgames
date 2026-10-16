"""Load cell interface and configuration."""

import abc
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import goggles as gg
import numpy as np
from typing_extensions import Self

from flowgames.can import CanBitrate

# Called with each new ``[lift, drag]`` reading, in mN.
ReadingCallback = Callable[[np.ndarray], None]

# The bitrates the load cell's firmware runs at.
_NODE_BITRATES = frozenset(
    {
        CanBitrate.RATE_125K,
        CanBitrate.RATE_250K,
        CanBitrate.RATE_500K,
        CanBitrate.RATE_1M,
    }
)

_BROADCAST_ADDRESS = 0xFF

_TIMES = (
    "startup_timeout_s",
    "stale_after_s",
    "reply_timeout_s",
    "tare_settle_s",
    "max_hold_s",
)


@dataclass(frozen=True)
class LoadCellConfig(gg.PrettyConfig):
    """Configuration for the load cell node.

    Attributes:
        name: The node's name.
        first_episode_number: Number of the first episode.
        info_topic: Topic the node's lifecycle messages go to.
        channel: Kvaser CAN channel index.
        bitrate: The bus bitrate; the node runs at 125k, 250k, 500k or 1M.
        node: The load cell's node address.
        startup_timeout_s: How long to wait for a first reading.
        stale_after_s: A reading older than this is not reported.
        reply_timeout_s: How long to wait for the tare's answer.
        tare_settle_s: How long the readings settle after a tare.
        max_hold_s: How long the node may go without a good reading,
            outside a tare, before the run is ended.
        tare_at_startup: Whether the node tares when it starts. Off for a
            run that starts with the flow already running, since a tare
            then zeroes the flow's own drag.
        filter_configs: The filter chain each good reading goes through;
            none by default.
    """

    name: str = "flowgames.load_cell"
    first_episode_number: int = 0
    info_topic: str = "system.info"
    channel: int = 0
    bitrate: CanBitrate = CanBitrate.RATE_1M
    node: int = 108
    startup_timeout_s: float = 2.0
    stale_after_s: float = 0.1
    reply_timeout_s: float = 1.0
    tare_settle_s: float = 2.0
    max_hold_s: float = 1.0
    tare_at_startup: bool = True
    filter_configs: list[gg.filters.FilterConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validates every field and resolves a YAML bitrate string.

        Raises:
            ValueError: If any field is invalid.
        """
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string.")
        if not isinstance(self.info_topic, str) or not self.info_topic:
            raise ValueError("info_topic must be a non-empty string.")
        if not _is_int(self.first_episode_number) or (
            self.first_episode_number < 0
        ):
            raise ValueError(
                "first_episode_number must be a non-negative integer."
            )
        if not _is_int(self.channel) or self.channel < 0:
            raise ValueError("channel must be a non-negative integer.")
        if not _is_int(self.node) or not 0 <= self.node < _BROADCAST_ADDRESS:
            raise ValueError(
                f"node must be an integer in 0..254 (0xFF is broadcast), got "
                f"{self.node!r}."
            )
        object.__setattr__(self, "bitrate", _node_bitrate(self.bitrate))
        for name in _TIMES:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive number of seconds, got "
                    f"{value!r}."
                )
        if not isinstance(self.tare_at_startup, bool):
            raise ValueError("tare_at_startup must be true or false.")

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """Creates a LoadCellConfig from a configuration dictionary.

        Args:
            config: The configuration dictionary, as read from YAML.

        Returns:
            The validated configuration.
        """
        cfg = dict(config)
        cfg["filter_configs"] = [
            gg.filters.FilterConfig.from_config(fc)
            for fc in cfg.get("filter_configs", [])
        ]
        return super().from_config(cfg)


def _is_int(value: Any) -> bool:
    """Whether ``value`` is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _node_bitrate(value: Any) -> CanBitrate:
    """Resolves a bitrate, refusing one the load cell cannot run at.

    Args:
        value: A ``CanBitrate`` or its YAML string, such as ``"1M"``.

    Returns:
        The bitrate.

    Raises:
        ValueError: If it is not 125K, 250K, 500K or 1M.
    """
    try:
        bitrate = CanBitrate(value)
    except ValueError:
        bitrate = None
    if bitrate is None or bitrate not in _NODE_BITRATES:
        raise ValueError(
            f"bitrate must be 125K, 250K, 500K or 1M for the load cell, got "
            f"{value!r}."
        )
    return bitrate


class LoadCell(abc.ABC):
    """A lift/drag load cell, as the load cell node drives it."""

    @abc.abstractmethod
    def read(self) -> np.ndarray:
        """Returns the latest lift and drag, in mN.

        Returns:
            ``[lift, drag]``, NaN where no good reading is available.
        """

    @abc.abstractmethod
    def tare(self) -> None:
        """Zeroes both channels on their present load, and lets it settle."""

    @abc.abstractmethod
    def close(self) -> None:
        """Releases the load cell; safe to call twice."""

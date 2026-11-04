"""Module defining the base classes for FlowGames components."""

from __future__ import annotations

import abc
from collections.abc import Callable
from dataclasses import fields
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.environment.types import (
    COMPONENT_LIFECYCLE_COMMANDS as VALID_CMDS,
)
from flowgames.environment.types import (
    INJECTED_KEYS_KEY,
    FlowGamesCmd,
    FlowGamesInfo,
)
from flowgames.logging import start_episode_logging, stop_episode_logging
from flowgames.transport import (
    LIFECYCLE_DELIVERY_TIMEOUT_S,
    FlowGamesNode,
    wait_for_delivery,
)


def warn_unknown_config_keys(
    config_dict: dict,
    config_cls: Any,
    *,
    scope: str,
    subject: str,
    launcher_keys: frozenset[str] = frozenset(),
) -> None:
    """Warn about config keys that nothing will read.

    ``gg.PrettyConfig.from_config`` silently drops keys that are not fields
    of the config class, so a typo'd key loads the default and misbehaves
    without a trace. A key is accepted if it is a field of ``config_cls``,
    listed in ``launcher_keys`` (read by the component's launch function
    rather than the config class), or recorded under ``INJECTED_KEYS_KEY``
    (added by the orchestrator that spawned the process, which records the
    names of the keys it injects there). Every other key is warned about,
    naming the dropped keys and the known fields.

    Args:
        config_dict: The raw config dict handed to the component.
        config_cls: The dataclass type the config is parsed into.
        scope: Goggles logger scope to emit the warning under.
        subject: Description of the component, used in the warning message.
        launcher_keys: Keys consumed by the component's launch function.
    """
    declared = {f.name for f in fields(config_cls)}
    injected = set(config_dict.get(INJECTED_KEYS_KEY, ())) | {INJECTED_KEYS_KEY}
    unknown = set(config_dict) - declared - launcher_keys - injected
    if unknown:
        gg.get_logger(scope, scope=scope).warning(
            f"Ignoring unrecognized {subject} config key(s): "
            f"{sorted(unknown)}. These are silently dropped (likely a typo "
            f"or a stale flat-config name). Known fields: {sorted(declared)}."
        )


class Component(abc.ABC):
    """Base class for components that provide callbacks to a publisher."""

    def register_callbacks(self, cls: Any) -> None:
        """Register the callbacks for this component in the given class.

        Args:
            cls: The class instance to register callbacks on.

        Raises:
            AttributeError: If a callback name already exists on the class.
        """
        callbacks = self.get_callbacks()
        for name, callback in callbacks.items():
            if hasattr(cls, name):
                raise AttributeError(
                    f"Callback '{name}' already exists on {cls!r}"
                )
            setattr(cls, name, callback)

    def get_callbacks(self) -> dict[str, Callable[..., Any]]:
        """Return the callbacks for this component.

        Returns:
            A dictionary mapping callback names to callables.
        """
        return {}


class ComponentNode(FlowGamesNode, abc.ABC):
    """Base TinyNode handling only shared FlowGames lifecycle commands."""

    def __init__(
        self,
        *,
        name: str,
        network_config: TinyNetworkConfig,
        info_topic: str,
    ) -> None:
        """Initializes the ComponentNode.

        Args:
            name: The name of the TinyNode.
            network_config: The TinyNetworkConfig for this node.
            info_topic: The topic to publish FlowGamesInfo messages on.
        """
        self.info_topic = info_topic
        super().__init__(
            name=name,
            network_config=network_config,
            reliable_topics={info_topic},
        )

    def on_cmd(self, cmd_dict: dict) -> None:
        """Handle shared lifecycle commands; delegate component-specific."""
        cmd = FlowGamesCmd.from_dict(cmd_dict)

        if cmd.command == "stop":
            stop_episode_logging(create_next_logger=False)
            self.stop()
            return

        if cmd.command == "stop_episode":
            self.episode_number += 1
            stop_episode_logging()
            self.set_loggers()
            self.ready()
            return

        if cmd.command == "start_episode":
            episode_start_time_raw = cmd.data.get("episode_start_time", None)
            if episode_start_time_raw is None:
                raise ValueError(
                    "start_episode requires 'episode_start_time' in command"
                    " data"
                )
            try:
                episode_start_time = float(episode_start_time_raw)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    "start_episode requires a numeric 'episode_start_time'"
                ) from e
            start_episode_logging(episode_start_time=episode_start_time)
            self.ready()
            return

        self._on_cmd(cmd)

    def ready(self) -> None:
        """Publish a ready state for this node."""
        info_msg = FlowGamesInfo(
            node_id=self.name,
            state="ready",
        )
        self.publish(self.info_topic, info_msg.to_dict())

    def fatal(self, error_message: str) -> None:
        """Publish a fatal error state for this node.

        Args:
            error_message: Description of the fatal error that occurred.
        """
        info_msg = FlowGamesInfo(
            node_id=self.name,
            state="fatal",
            error_message=error_message,
        )
        self.publish(self.info_topic, info_msg.to_dict())

    def terminated(self) -> None:
        """Publish a terminated state for this node.

        Delivery is awaited under one bounded deadline. A stalled subscriber
        is reported through Goggles but cannot prevent resource cleanup.
        """
        info_msg = FlowGamesInfo(
            node_id=self.name,
            state="terminated",
        )
        futures = self.publish(self.info_topic, info_msg.to_dict())
        wait_for_delivery(
            futures,
            timeout_s=LIFECYCLE_DELIVERY_TIMEOUT_S,
            logger=getattr(self, "transport_logger", None),
            context=f"{self.name} terminated state",
        )
        if hasattr(self, "_transport"):
            # Close dispatchers before the launcher calls gg.finish() so the
            # final completed/dropped/failed snapshot is not lost at atexit.
            self.shutdown()

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        """Handle commands specific to subclasses.

        Args:
            cmd: Parsed command.

        Raises:
            ValueError: Always, because the base class does not define extra
            commands.
        """
        raise ValueError(
            f"Received invalid command: {cmd.command}. Valid commands are:"
            f" {VALID_CMDS}"
        )

    @abc.abstractmethod
    def set_loggers(self) -> None:
        """Refresh logger references (general + episodic)."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop the node and underlying resources."""

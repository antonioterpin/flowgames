"""TinyROS publisher node for the simulated water channel."""

from __future__ import annotations

import functools
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.component import ComponentNode
from flowgames.logging import (
    create_component_loggers,
    get_loggers,
    log_value,
)
from flowgames.sim_water_channel.channel import (
    ChannelConfig,
    SimWaterChannel,
    UpdateStateFn,
)

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


class ChannelPublisher(ComponentNode):
    """TinyROS node that publishes water channel sensor data.

    This class handles:
    - Receiving actuator inputs via subscribed topics
    - Delegating simulation to SimWaterChannel
    - Publishing sensor outputs at configured rates
    - Handling lifecycle commands (start/stop episodes, stop)
    """

    def __init__(
        self,
        *,
        config: ChannelConfig,
        network_config: TinyNetworkConfig,
        update_state_fn: UpdateStateFn,
    ) -> None:
        """Initialize the channel publisher node.

        Args:
            config: ChannelConfig instance with mandatory fields:
                - name: Node identifier
                - cmd_topic: Topic for lifecycle commands
                - info_topic: Topic for "ready"/"terminated" signals
                - sensor_publish_hz: Dict mapping sensor topics to rates
                - state_update_config:
                    Parameters for update_state_fn (sim_params); update_hz
                    defines the launcher's independent physics rate
            network_config: TinyROS network config.
            update_state_fn: Function to update the channel state. Will receive
                (sim_params, actuator_values, sensor_values, state_values).
        """
        self.set_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in ChannelPublisher __init__"

        self.config = config
        self.episode_number = config.first_episode_number
        self.name = config.name
        self.network_config = network_config
        self.is_stopping = False

        # Determine topics from network config
        subs = self.network_config.get_subscribers_for_node(self.name)
        pubs = self.network_config.get_publishers_for_node(self.name)

        # Topics this node subscribes to = actuator physical outputs + cmd topic
        self.actuator_topics: list[str] = [
            t for t in subs.keys() if t != self.config.cmd_topic
        ]

        # Topics this node publishes = sensor data (info_topic is for lifecycle)
        self.sensor_topics: list[str] = [
            t for t in pubs.keys() if t != self.config.info_topic
        ]

        # Create the simulator, passing update_state_fn and sim_params
        # SimWaterChannel will bind them internally with functools.partial
        self.simulator = SimWaterChannel(
            update_state_fn=update_state_fn,
            sim_params=config.resolved_state_update_config,
            sensor_topics=self.sensor_topics,
        )

        # Initialize actuator values dict for each topic (thread-safe)
        with self.simulator._lock:
            for topic in self.actuator_topics:
                self.simulator.actuator_values[topic] = None

        # Create generic callbacks for each actuator topic
        for topic, cb_name in subs.items():
            # Skip cmd topic, it has special handling in ComponentNode
            if topic == self.config.cmd_topic:
                continue

            if hasattr(self, cb_name):
                raise RuntimeError(f"Callback {cb_name} already exists")
            cb_fn = functools.partial(self.on_actuator_topic, topic)
            setattr(self, cb_name, cb_fn)
            summary_logger.info(
                f"Created callback '{cb_name}' for topic '{topic}'."
            )

        # ComponentNode init
        super().__init__(
            name=self.name,
            network_config=self.network_config,
            info_topic=self.config.info_topic,
        )

    def on_actuator_topic(self, topic: str, data: Any) -> None:
        """Handle actuator topic callback.

        Args:
            topic: Topic name.
            data: Payload.
        """
        if topic not in self.simulator.actuator_values:
            raise ValueError(
                f"Received data on unregistered actuator topic "
                f"'{topic}' for node '{self.name}'."
            )
        self.simulator.on_actuator_data(topic, data)

        # Log received actuator data
        if episodic_logger:
            log_value(
                value=data,
                prefix=f"{self.name}/{topic}/received",
                logger_type="episodic",
            )

    @property
    def actuator_values(self) -> dict[str, Any]:
        """Access to simulator's actuator values dict (thread-safe copy).

        Returns:
            Copy of the actuator values dictionary at the time of call.
        """
        with self.simulator._lock:
            return self.simulator.actuator_values.copy()

    def set_loggers(self) -> None:
        """Set the loggers for the channel."""
        global summary_logger, episodic_logger
        _summary_logger, _episodic_logger = get_loggers()
        if _summary_logger is not None and _episodic_logger is not None:
            summary_logger, episodic_logger = (
                _summary_logger,
                _episodic_logger,
            )
        else:
            summary_logger, episodic_logger = create_component_loggers(
                name=(
                    self.config.name
                    if hasattr(self, "config")
                    else "flowgames.channel"
                ),
                first_episode_number=(
                    self.config.first_episode_number
                    if hasattr(self, "config")
                    else 0
                ),
            )

    def _set_loggers(self) -> None:
        """Set the component-specific loggers (empty for water channel)."""
        pass

    def stop(self) -> None:
        """Stop the channel node and cleanup resources."""
        assert (
            summary_logger is not None
        ), "summary_logger is None in ChannelPublisher stop"
        summary_logger.info("Stopping ChannelPublisher.")
        self.is_stopping = True

    def update_state(self) -> None:
        """Update sensor values from actuator values."""
        self.simulator.update_state()

    def publish_topic(self, topic: str) -> None:
        """Publish data on a given topic.

        Args:
            topic: Topic name.
        """
        if topic not in self.sensor_topics:
            raise ValueError(
                f"Attempted to publish on unregistered sensor topic "
                f"'{topic}' for node '{self.name}'."
            )
        sensor_value = self.simulator.get_sensor_value(topic)
        if sensor_value is None:
            # No data yet: update_state_fn returns None for a sensor when its
            # inputs are not ready. Gate (skip) the publish rather than emit
            # None, so the channel withholds sensor output until ready.
            if episodic_logger:
                episodic_logger.debug(
                    f"No data for sensor topic '{topic}'; skipping publish."
                )
            return
        self.publish(topic, sensor_value)

        # Log published sensor data
        if episodic_logger:
            log_value(
                value=sensor_value,
                prefix=f"{self.name}/{topic}/published",
                logger_type="episodic",
            )

    def publish_all(self) -> None:
        """Publish all topics currently stored in simulator."""
        for topic in self.sensor_topics:
            self.publish_topic(topic)

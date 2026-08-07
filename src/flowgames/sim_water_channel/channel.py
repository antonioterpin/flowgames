"""Simulated water channel node.

TinyROS node representing a simulated water channel for FlowGames.

Intent:
- This node represents the "water channel".
- It subscribes to actuator *physical outputs* (propellers, cylinders).
- It publishes physical quantities (e.g., flow field, torque).
- Scheduling/timers are handled externally (an outside function calls the
  publish/update methods at the desired rate).
"""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import goggles as gg

from flowgames.component import Component

# Update function signature:
# (sim_params, actuator_values, sensor_values, state_values)
# Returns: (sensor_values, state_values)
UpdateStateFn = Callable[
    [dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
    tuple[dict[str, Any], dict[str, Any]],
]


@dataclass(frozen=True)
class ChannelConfig(gg.PrettyConfig):
    """Configuration for the Simulated Water Channel.

    This dataclass holds all configuration parameters required to initialize
    a water channel node, including mandatory network topics and optional
    simulation parameters.

    Fields:
        name:
            Node name for network routing.
        cmd_topic:
            Topic receiving control commands (e.g., "start_episode").
        info_topic:
            Topic publishing node state ("ready", "terminated").
        sensor_publish_hz:
            Dict mapping sensor topic names to publish rates (Hz).
        state_update_config:
            Optional dict of parameters passed to update_state_fn. Its
            ``update_hz`` value also defines the independent physics clock;
            when absent, the fastest sensor rate is used.
        first_episode_number:
            Starting episode number for logging (default: 0).
    """

    name: str
    cmd_topic: str
    info_topic: str
    sensor_publish_hz: dict[str, float] = field(default_factory=dict)
    state_update_config: dict[str, Any] = field(default_factory=dict)
    first_episode_number: int = 0

    def __post_init__(self) -> None:
        """Validates the configuration parameters."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string.")
        if not isinstance(self.cmd_topic, str) or not self.cmd_topic:
            raise ValueError("cmd_topic must be a non-empty string.")
        if not isinstance(self.info_topic, str) or not self.info_topic:
            raise ValueError("info_topic must be a non-empty string.")
        if (
            not isinstance(self.first_episode_number, int)
            or self.first_episode_number < 0
        ):
            raise ValueError(
                "first_episode_number must be a non-negative integer."
            )
        if (
            not isinstance(self.sensor_publish_hz, dict)
            or not self.sensor_publish_hz
        ):
            raise ValueError(
                "sensor_publish_hz must be a non-empty dict "
                "mapping topic -> Hz."
            )
        for topic, hz in self.sensor_publish_hz.items():
            if not isinstance(topic, str) or not topic:
                raise ValueError(
                    "sensor_publish_hz keys must be non-empty strings."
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
        if not isinstance(self.state_update_config, dict):
            raise ValueError("state_update_config must be a dict.")
        configured_update_hz = self.state_update_config.get("update_hz")
        if configured_update_hz is not None and (
            isinstance(configured_update_hz, bool)
            or not isinstance(configured_update_hz, (int, float))
            or not math.isfinite(float(configured_update_hz))
            or float(configured_update_hz) <= 0
        ):
            raise ValueError(
                "state_update_config['update_hz'] must be a positive finite "
                "number (Hz)."
            )

    @property
    def state_update_hz(self) -> float:
        """Return the configured physics rate or the fastest sensor rate."""
        configured_update_hz = self.state_update_config.get("update_hz")
        if configured_update_hz is not None:
            return float(configured_update_hz)
        return max(float(hz) for hz in self.sensor_publish_hz.values())

    @property
    def resolved_state_update_config(self) -> dict[str, Any]:
        """Return simulator parameters containing the resolved update rate."""
        sim_params = dict(self.state_update_config)
        sim_params.setdefault("update_hz", self.state_update_hz)
        return sim_params


class SimWaterChannel(Component):
    """Simulates water channel physics and state updates.

    This class handles the core simulation logic and state management:
    - Updates internal state based on actuator inputs
    - Computes physical quantities (flow field, pressure, etc)
    - Provides thread-safe access to current sensor and state values
    """

    def __init__(
        self,
        update_state_fn: UpdateStateFn,
        sim_params: dict[str, Any],
        sensor_topics: list[str],
    ) -> None:
        """Initialize the water channel simulator.

        Args:
            update_state_fn: Function to update channel state.
            sim_params: Simulation parameters to bind to update_state_fn.
            sensor_topics: List of sensor topic names.
        """
        # Thread-safe access to state dictionaries
        self._lock = threading.Lock()

        # Bind sim_params to update_state_fn once at initialization
        self.update_state_fn = functools.partial(update_state_fn, sim_params)
        self.sensor_topics = sensor_topics

        # Store latest actuator values by topic
        self.actuator_values: dict[str, Any] = {}

        # Store latest sensor values by topic
        self.sensor_values: dict[str, Any] = {t: None for t in sensor_topics}

        # Store sim-channel internal state (updated by update_state_fn)
        # Empty dict tells update_state_fn to initialize default state
        self.state_values: dict[str, Any] = {}

    def reset(self) -> None:
        """Restore the channel to its initial, pre-command state."""
        with self._lock:
            self.actuator_values = {}
            self.sensor_values = {t: None for t in self.sensor_topics}
            self.state_values = {}

    def on_actuator_data(self, topic: str, data: Any) -> None:
        """Handle actuator data received for a topic.

        Records the latest actuator value (thread-safe) but does **not** advance
        the physics. In the bus pipeline the channel samples the actuator's
        latest value **once per periodic tick** (``channel_launcher`` calls
        :meth:`update_state` at the configured physics rate), not
        once per actuator message. This keeps the state-update rate equal to the
        physics tick rate, which is the time base ``update_state_fn`` assumes:
        e.g. ``resonant_drag_law`` derives its clock from an internal step
        counter, so an extra update per actuator message would double-advance
        that clock and distort the law's time base. The bus pipeline always runs
        a periodic physics tick, so this
        callback only needs to record the value and let the tick sample it. The
        pull-based RPC path records through :meth:`record_actuators` and runs
        its own periodic tick for the same reason (see
        :class:`~flowgames.sim_water_channel.rpc.ChannelStateServer`).

        Args:
            topic: Actuator topic name.
            data: Actuator data payload.
        """
        with self._lock:
            self.actuator_values[topic] = data

    def update_state(self) -> None:
        """Update sensor_values and state_values from actuator_values.

        Notes:
            - update_state_fn must return
                (sensor_values, state_values), both dicts.
            - sim_params are pre-bound to update_state_fn via functools.partial.
            - Thread-safe via lock protection of state dictionaries.
        """
        with self._lock:
            sensor_values, state_values = self.update_state_fn(
                self.actuator_values.copy(),
                self.sensor_values.copy(),
                self.state_values.copy(),
            )

            if not isinstance(sensor_values, dict):
                raise ValueError(
                    "update_state_fn did not return a dict for sensor_values."
                )
            if not isinstance(state_values, dict):
                raise ValueError(
                    "update_state_fn did not return a dict for state_values."
                )
            missing = [t for t in self.sensor_topics if t not in sensor_values]
            if missing:
                raise ValueError(
                    "update_state_fn did not return values for all "
                    "sensor topics. "
                    f"Missing: {missing}"
                )
            extra = [
                t for t in sensor_values.keys() if t not in self.sensor_topics
            ]
            if extra:
                raise ValueError(
                    "update_state_fn returned values for unknown "
                    "sensor topics. "
                    f"Extra: {extra}"
                )
            self.sensor_values = sensor_values
            self.state_values = state_values

    def get_sensor_value(self, topic: str) -> Any:
        """Get the latest sensor value for a topic.

        Thread-safe read of sensor value.

        Args:
            topic: Sensor topic name.

        Returns:
            The latest sensor value, or None if not computed yet.
        """
        with self._lock:
            if topic not in self.sensor_values:
                raise ValueError(
                    f"Topic '{topic}' is not a known sensor topic."
                )
            return self.sensor_values[topic]

    def record_actuators(self, values: dict[str, Any]) -> None:
        """Record several actuator values at once without advancing physics.

        The multi-actuator counterpart of :meth:`on_actuator_data`, for
        callers that drive the physics from their own periodic tick. Every
        pipeline records and ticks separately, so the update rate is the
        tick rate rather than however often commands happen to arrive --
        which is the time base ``update_state_fn`` assumes.

        Args:
            values: Mapping of actuator topic name to its latest value.
        """
        with self._lock:
            self.actuator_values.update(values)

    def set_actuators(self, values: dict[str, Any]) -> None:
        """Set several actuator values at once, then recompute state once.

        Records through :meth:`record_actuators` and advances the physics
        immediately, so the update rate follows the caller's push rate. Use
        it only where that is intended (a test driving the law step by
        step); pipelines should record and run their own periodic tick.

        Args:
            values: Mapping of actuator topic name to its latest value.
        """
        self.record_actuators(values)
        self.update_state()

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of all current sensor values.

        Returns:
            Mapping of sensor topic name to its latest value (``None`` for
            any sensor not yet computed).
        """
        with self._lock:
            return dict(self.sensor_values)

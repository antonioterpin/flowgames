"""Launcher for the Water Channel node."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.logging import (
    create_component_loggers,
    get_loggers,
    log_value,
    log_values,
    set_loggers,
)
from flowgames.sim_water_channel.channel import (
    ChannelConfig,
    UpdateStateFn,
)
from flowgames.sim_water_channel.publisher import ChannelPublisher
from flowgames.sim_water_channel.utils import input_checks

logger = gg.get_logger(
    "flowgames.sim.channel_launcher",
    scope="flowgames.sim.channel_launcher",
    with_metrics=True,
)


class _ScheduledChannel(Protocol):
    """Minimal channel behavior required by the periodic scheduler."""

    def update_state(self) -> None:
        """Advance the channel physics once."""

    def publish_topic(self, topic: str) -> None:
        """Publish the latest value for one sensor topic."""


@dataclass
class _ChannelSchedule:
    """Independent periodic schedules for physics and sensor publication."""

    update_period: float
    next_update: float
    publish_periods: dict[str, float]
    next_publish: dict[str, float]

    @property
    def soonest_deadline(self) -> float:
        """Return the earliest physics or sensor deadline."""
        return min(self.next_update, *self.next_publish.values())

    @staticmethod
    def _next_deadline(
        previous_deadline: float,
        period: float,
        completed_at: float,
    ) -> float:
        """Advance once, dropping missed ticks and re-anchoring after stalls."""
        next_deadline = previous_deadline + period
        if next_deadline <= completed_at:
            return completed_at + period
        return next_deadline

    def complete_update(self, completed_at: float) -> None:
        """Advance the physics deadline after one completed update."""
        self.next_update = self._next_deadline(
            self.next_update, self.update_period, completed_at
        )

    def complete_publish(self, topic: str, completed_at: float) -> None:
        """Advance one sensor deadline after its publication completes."""
        self.next_publish[topic] = self._next_deadline(
            self.next_publish[topic],
            self.publish_periods[topic],
            completed_at,
        )


def _setup_loggers(
    channel_config: ChannelConfig,
    run_start_time: float | None,
) -> tuple[gg.GogglesLogger, gg.GogglesLogger]:
    """Create, register, and return the channel's general/episodic loggers."""
    summary_logger, episodic_logger = create_component_loggers(
        name=channel_config.name,
        first_episode_number=channel_config.first_episode_number,
        run_start_time=run_start_time,
    )
    set_loggers(summary_logger, episodic_logger)
    summary_logger, episodic_logger = get_loggers()
    assert (
        summary_logger is not None
    ), "summary_logger is None in channel_launcher"
    assert (
        episodic_logger is not None
    ), "episodic_logger is None in channel_launcher"
    return summary_logger, episodic_logger


def _align_deadline(start_time: float, period: float, now: float) -> float:
    """Return the first deadline on ``start_time``'s grid at or after now."""
    if start_time >= now:
        return start_time
    elapsed_periods = math.ceil((now - start_time) / period)
    return start_time + elapsed_periods * period


def _build_schedule(
    channel: ChannelPublisher,
    channel_config: ChannelConfig,
    run_start_time: float | None,
    summary_logger: gg.GogglesLogger,
) -> tuple[_ChannelSchedule, dict[str, int], dict[str, float]]:
    """Build independent physics and per-topic sensor schedules.

    Initial deadlines are synchronized to ``run_start_time`` so the physics
    and sensor samplers stay in phase with the other components.
    """
    name = channel_config.name
    now0 = time.perf_counter()
    start_time = run_start_time if run_start_time is not None else now0
    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node '{name}'. "
            "Defaulting to current time.perf_counter()."
        )

    periods: dict[str, float] = {}
    next_publish: dict[str, float] = {}
    for topic, hz in channel_config.sensor_publish_hz.items():
        # Skip topics not published by this channel (allows shared schedules).
        if topic not in channel.sensor_topics:
            continue
        period = 1.0 / float(hz)
        periods[topic] = period
        next_publish[topic] = _align_deadline(start_time, period, now0)

    publish_counter = {t: 0 for t in next_publish}
    last_publish_time = {t: now0 for t in next_publish}
    update_period = 1.0 / channel_config.state_update_hz
    schedule = _ChannelSchedule(
        update_period=update_period,
        next_update=_align_deadline(start_time, update_period, now0),
        publish_periods=periods,
        next_publish=next_publish,
    )
    return schedule, publish_counter, last_publish_time


def _process_due_work(
    channel: _ScheduledChannel,
    schedule: _ChannelSchedule,
    name: str,
    last_publish_time: dict[str, float],
    publish_counter: dict[str, int],
    episodic_logger: gg.GogglesLogger | None,
) -> bool:
    """Run at most one due physics step, then publish due sensor samples.

    Returns whether a physics update ran. Missed periodic work is dropped:
    each schedule advances only once and re-anchors a full period after a
    stall rather than replaying overdue work as a burst.
    """
    now = time.perf_counter()
    updated = now >= schedule.next_update
    if updated:
        start_update_time = now
        channel.update_state()
        time_after_update = time.perf_counter()
        schedule.complete_update(time_after_update)
        if episodic_logger:
            log_value(
                value=float(time_after_update - start_update_time),
                prefix=f"timing/{name}/update_state_fn_s",
                logger_type="episodic",
            )

    now = time.perf_counter()
    due_topics = [
        topic
        for topic, deadline in schedule.next_publish.items()
        if now >= deadline
    ]
    for t in due_topics:
        start_publish_time = time.perf_counter()
        channel.publish_topic(t)
        time_after_publish = time.perf_counter()
        publish_counter[t] += 1

        if episodic_logger:
            metric_name = t.strip("/").replace("/", "_")
            log_values(
                {
                    f"timing/{name}/{t}/publish_time_s": (
                        time_after_publish - start_publish_time
                    ),
                    f"timing/{name}/dt_pub_{metric_name}_s": (
                        time_after_publish - last_publish_time[t]
                    ),
                },
                "episodic",
                sampled_at=time_after_publish,
            )

        last_publish_time[t] = time_after_publish
        schedule.complete_publish(t, time_after_publish)
    return updated


def _sleep_until_next(schedule: _ChannelSchedule) -> None:
    """Sleep briefly until the soonest deadline (capped to stay stoppable)."""
    sleep_for = max(schedule.soonest_deadline - time.perf_counter(), 0.0)
    time.sleep(min(0.001, sleep_for))


def launch_sim_water_channel(
    config: dict[str, Any],
    _: AgentsConfig,
    network_config: TinyNetworkConfig,
    *,
    update_state_fn: UpdateStateFn,
) -> None:
    """Launch the Water Channel node.

    Publishing behavior:
        - Physics advances at state_update_config.update_hz, independently of
          the sensor publication rates. If omitted, it defaults to the fastest
          sensor rate for backward-compatible single-rate configurations.
        - Sensor data is sampled at the rates configured in sensor_publish_hz.
        - Simulation loop starts immediately;
            update_state_fn must handle None actuator values.
        - Publishes "ready" state at startup and "terminated" state on shutdown.
        - Actuator callbacks only record the latest value; physics updates are
          periodic and sample those latest values.

    Args:
        config: User config dict with required keys:
            - name: Node identifier
            - cmd_topic: Topic for lifecycle commands
            - info_topic: Topic for state signals
            - sensor_publish_hz:
                Dict[str, float] mapping sensor topics to rates (Hz)
            And optional keys:
            - state_update_config:
                Dict of parameters passed to update_state_fn (sim_params)
            - first_episode_number:
                Starting episode number for logging (default: 0)
        _: AgentsConfig (unused).
        network_config: TinyROS network config.
        update_state_fn: Function to update the channel state. Receives
            (sim_params, actuator_values, sensor_values, state_values).
    """
    input_checks(config, network_config, update_state_fn)

    channel_config = ChannelConfig.from_config(config)
    name = channel_config.name
    run_start_time = config.get("run_start_time")

    summary_logger, episodic_logger = _setup_loggers(
        channel_config, run_start_time
    )
    summary_logger.info(f"Starting water channel launcher for node '{name}'.")
    summary_logger.info(
        f"Physics update rate: {channel_config.state_update_hz:g} Hz."
    )
    log_value(
        value=channel_config.state_update_hz,
        prefix=f"{name}/state_update_hz",
        logger_type="summary",
    )

    # The state_update_config binding happens inside ChannelPublisher.
    channel = ChannelPublisher(
        config=channel_config,
        network_config=network_config,
        update_state_fn=update_state_fn,
    )
    channel.ready()

    update_counter = 0
    publish_counter: dict[str, int] = {}
    try:
        with gg.GracefulShutdown() as g:
            schedule, publish_counter, last_publish_time = _build_schedule(
                channel, channel_config, run_start_time, summary_logger
            )

            while not channel.is_stopping and not g.stop:
                if _process_due_work(
                    channel,
                    schedule,
                    name,
                    last_publish_time,
                    publish_counter,
                    episodic_logger,
                ):
                    update_counter += 1
                _sleep_until_next(schedule)

    except Exception as e:
        summary_logger.error(f"Exception in water channel launcher: {e}")
        channel.fatal(str(e))

    finally:
        channel.terminated()
        assert (
            summary_logger is not None
        ), "summary_logger is None in launch_sim_water_channel teardown"
        summary_logger.info(f"Total updates performed: {update_counter}")
        for topic, count in publish_counter.items():
            log_value(
                value=count,
                prefix=f"{name}/{topic}/total_publish_attempts",
                logger_type="summary",
            )
        summary_logger.info("Water channel has been stopped.")
        gg.finish()


def launch_sim_water_channel_noop(
    config: dict[str, Any],
    _: AgentsConfig,
    network_config: TinyNetworkConfig,
    *,
    update_state_fn: UpdateStateFn,
) -> None:
    """No-op launcher when FLOWGAMES_SIM is disabled.

    Validates the config and sets up loggers, then idles (the real channel
    only runs in simulation).

    Args:
        config: User config dict (name, logging config, etc).
        _: AgentsConfig (unused).
        network_config: TinyROS network config.
        update_state_fn: Function to update the channel state (unused).
    """
    input_checks(config, network_config, update_state_fn)

    channel_config = ChannelConfig.from_config(config)
    run_start_time = config.get("run_start_time")

    summary_logger, _episodic_logger = _setup_loggers(
        channel_config, run_start_time
    )
    summary_logger.info("FLOWGAMES_SIM disabled: water channel in noop mode.")

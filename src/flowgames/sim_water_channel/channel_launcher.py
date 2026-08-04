"""Launcher for the Water Channel node."""

from __future__ import annotations

import time
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.logging import (
    create_component_loggers,
    get_loggers,
    log_value,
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


def _build_publish_schedule(
    channel: ChannelPublisher,
    channel_config: ChannelConfig,
    run_start_time: float | None,
    summary_logger: gg.GogglesLogger,
) -> tuple[
    dict[str, float], dict[str, float], dict[str, int], dict[str, float]
]:
    """Build per-topic publish periods and initial deadlines.

    Returns ``(periods, next_publish, publish_counter, last_publish_time)``,
    each keyed by the sensor topics this channel actually publishes. Initial
    deadlines are synchronized to ``run_start_time`` so the channel stays in
    phase with the other components.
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
        next_sample = start_time
        while next_sample < now0:
            next_sample += period
        next_publish[topic] = next_sample

    publish_counter = {t: 0 for t in next_publish}
    last_publish_time = {t: now0 for t in next_publish}
    return periods, next_publish, publish_counter, last_publish_time


def _process_due_topics(
    channel: ChannelPublisher,
    due_topics: list[str],
    name: str,
    now: float,
    periods: dict[str, float],
    next_publish: dict[str, float],
    last_publish_time: dict[str, float],
    publish_counter: dict[str, int],
    episodic_logger: gg.GogglesLogger | None,
) -> None:
    """Run one state update and publish every currently-due sensor topic.

    Mutates ``next_publish``, ``last_publish_time``, and ``publish_counter``
    in place, advancing each due topic's deadline (catching up if behind).
    """
    start_update_time = time.perf_counter()
    channel.update_state()
    time_after_update = time.perf_counter()
    if episodic_logger:
        log_value(
            value=float(time_after_update - start_update_time),
            prefix=f"timing/{name}/update_state_fn_s",
            logger_type="episodic",
        )

    for t in due_topics:
        start_publish_time = time.perf_counter()
        channel.publish_topic(t)
        time_after_publish = time.perf_counter()
        publish_counter[t] += 1

        if episodic_logger:
            log_value(
                value=float(time_after_publish - start_publish_time),
                prefix=f"timing/{name}/{t}/publish_time_s",
                logger_type="episodic",
            )
            metric_name = t.strip("/").replace("/", "_")
            log_value(
                value=float(time_after_publish - last_publish_time[t]),
                prefix=f"timing/{name}/dt_pub_{metric_name}_s",
                logger_type="episodic",
            )

        last_publish_time[t] = time_after_publish
        period = periods[t]
        while next_publish[t] <= now:
            next_publish[t] += period


def _sleep_until_next(next_publish: dict[str, float]) -> None:
    """Sleep briefly until the soonest deadline (capped to stay stoppable)."""
    soonest = (
        min(next_publish.values())
        if next_publish
        else time.perf_counter() + 0.001
    )
    sleep_for = max(soonest - time.perf_counter(), 0.0)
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
        - Sensor data is sampled at the rates configured in sensor_publish_hz.
        - Simulation loop starts immediately;
            update_state_fn must handle None actuator values.
        - Publishes "ready" state at startup and "terminated" state on shutdown.
        - Both event-driven (on actuator callback)
            and periodic (timer-based) updates.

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
            periods, next_publish, publish_counter, last_publish_time = (
                _build_publish_schedule(
                    channel, channel_config, run_start_time, summary_logger
                )
            )

            while not channel.is_stopping and not g.stop:
                now = time.perf_counter()
                due_topics = [
                    t for t, t_next in next_publish.items() if now >= t_next
                ]
                if due_topics:
                    update_counter += 1
                    _process_due_topics(
                        channel,
                        due_topics,
                        name,
                        now,
                        periods,
                        next_publish,
                        last_publish_time,
                        publish_counter,
                        episodic_logger,
                    )
                _sleep_until_next(next_publish)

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
                prefix=f"{name}/{topic}/total_published",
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

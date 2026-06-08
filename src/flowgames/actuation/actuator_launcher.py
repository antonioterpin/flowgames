"""Launcher for the Actuator node."""

import time
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.actuation.actuator import get_actuator_config_from_dict
from flowgames.actuation.controller import ActuationController
from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesInfo
from flowgames.logging import (
    create_component_loggers,
    get_loggers,
    log_value,
    set_loggers,
)
from flowgames.utils import POLLING_TIME_S


def launch_actuator(
    config: dict[str, Any],
    _: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch the Actuator node.

    Publishing/logging rules:
        - Feedback is sampled at `sampling_hz`.
        - Publishing and logging are controlled independently by flags.
        - If publishing: must have exactly one data publisher topic excluding
        the info topic.

    Args:
        config: User config dict (name, actuator params, etc).
        _: AgentsConfig (unused).
        network_config: TinyROS network config.
    """
    actuator_config = get_actuator_config_from_dict(config)
    name = actuator_config.name
    mode = actuator_config.actuation_mode  # e.g. "speed", "current", or "position"
    info_topic = actuator_config.info_topic
    run_start_time = config.get("run_start_time")

    global summary_logger, episodic_logger
    _summary_logger, _episodic_logger = create_component_loggers(
        name=name,
        first_episode_number=actuator_config.first_episode_number,
        run_start_time=run_start_time,
    )
    set_loggers(_summary_logger, _episodic_logger)
    summary_logger, episodic_logger = get_loggers()
    assert summary_logger is not None, "summary_logger is None in actuator_launcher"
    assert episodic_logger is not None, "episodic_logger is None in actuator_launcher"

    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node '{name}'. "
            "Defaulting to current time.monotonic()."
        )

    summary_logger.info(f"Starting actuator launcher for node '{name}'.")
    controller = ActuationController(
        actuator_config=actuator_config,
        network_config=network_config,
    )
    summary_logger.info(
        f"Actuation controller initialized.(hw={controller.actuator.hw}, mode={mode})"
    )

    hw = getattr(controller.actuator, "hw", None)
    if hw is None:
        raise ValueError(
            "Actuator instance must have 'hw' attribute indicating "
            "whether running on hardware or simulation."
        )
    hw = bool(hw)
    should_publish = bool(config.get("publish_feedback", False))
    should_log = bool(config.get("log_feedback", True))

    # In simulation, validate delay params
    sim_publish_delay_min_s = float(config.get("sim_publish_delay_min_s", 0.0))
    sim_publish_delay_max_s = float(config.get("sim_publish_delay_max_s", 0.0))
    if not hw:
        if sim_publish_delay_min_s < 0.0 or sim_publish_delay_max_s < 0.0:
            raise ValueError("sim_publish_delay_min_s/max_s must be >= 0.0")
        if sim_publish_delay_max_s < sim_publish_delay_min_s:
            raise ValueError(
                "sim_publish_delay_max_s must be >= sim_publish_delay_min_s"
            )

    # Determine topic if publishing is required
    topic = ""
    sampling_hz = float(config.get("sampling_hz", 0.0))
    if (should_publish or should_log) and sampling_hz <= 0.0:
        raise ValueError(
            "sampling_hz must be > 0.0 when publish_feedback or log_feedback is enabled."
        )
    period = 0.0
    sample_counter = 0
    publish_counter = {mode: 0}  # Track publications per mode

    if should_publish:
        pub = network_config.get_publishers_for_node(actuator_config.name)
        topics = [t for t in pub.keys() if t != info_topic]

        if not topics:
            raise ValueError(
                f"Actuator node '{name}' is configured to publish "
                "but no publisher topic is configured for this node."
            )
        if len(topics) != 1:
            raise ValueError(
                f"Actuator node '{name}' must publish on exactly one topic, other than the info topic '{info_topic}', "
                f"but {len(topics)} publisher topics are configured."
            )

        topic: str = next(iter(topics))

        period = 1.0 / sampling_hz
        summary_logger.info(
            f"Actuator launcher started with publishing enabled: "
            f"hw={hw}, topic='{topic}', sampling_hz={sampling_hz}, log_feedback={should_log}."
        )
    elif should_log:
        period = 1.0 / sampling_hz
        summary_logger.info(
            f"Actuator launcher started with logging-only mode: "
            f"hw={hw}, sampling_hz={sampling_hz}."
        )
    else:
        summary_logger.info(
            f"Actuator launcher started with publishing and logging disabled: hw={hw}, mode={mode}."
        )

    # send "ready" info message to environment
    info_msg = FlowGamesInfo(
        node_id=name,
        state="ready",
    )
    controller.publish(info_topic, info_msg.to_dict())

    now = time.monotonic()
    start_time: float = run_start_time if run_start_time is not None else now
    while start_time < now:
        start_time += period
    delay: float = 0.0
    last_publish_time: float = time.monotonic()

    try:
        with gg.GracefulShutdown() as g:

            while not controller.is_stopping and not g.stop:

                if not should_publish and not should_log:
                    time.sleep(POLLING_TIME_S)
                    continue

                time_elapsed = time.monotonic() - start_time
                if time_elapsed < period * sample_counter + delay:
                    time.sleep(POLLING_TIME_S)
                    continue

                start_feedback_time = time.monotonic()
                feedback: np.ndarray = np.asarray(controller.actuator.get_feedback())
                feedback_time = time.monotonic() - start_feedback_time
                if should_log:
                    log_value(
                        value=feedback_time,
                        prefix=f"timing/{name}/get_feedback_s",
                        logger_type="episodic",
                    )

                # Publish feedback (use current actuator mode for logging)
                current_mode = controller.actuator.mode
                if should_log:
                    log_value(
                        value=feedback,
                        prefix=f"{name}/measured_{current_mode}",
                        logger_type="episodic",
                    )

                if should_publish:
                    controller.publish(topic, feedback)

                    if should_log:
                        log_value(
                            value=time.monotonic() - last_publish_time,
                            prefix=f"timing/{name}/time_since_last_publish_s",
                            logger_type="episodic",
                        )
                    last_publish_time = time.monotonic()

                    # Track publications per mode
                    if current_mode not in publish_counter:
                        publish_counter[current_mode] = 0
                    publish_counter[current_mode] += 1

                sample_counter += 1

                # Simulated delay
                if should_publish and (not hw) and (sim_publish_delay_max_s > 0.0):
                    delay = np.random.uniform(
                        sim_publish_delay_min_s,
                        sim_publish_delay_max_s,
                    )
                    episodic_logger.info(
                        f"Adding simulated publish delay "
                        f"U[{sim_publish_delay_min_s}, {sim_publish_delay_max_s}] s"
                    )
                    if should_log:
                        log_value(
                            value=float(delay),
                            prefix=f"timing/{name}/{current_mode}_publish_delay_s",
                            logger_type="episodic",
                        )

    except Exception as e:
        assert (
            summary_logger is not None
        ), "summary_logger is None in actuator_launcher exception handler"
        summary_logger.error(f"Exception in actuator launcher: {e}")
        controller.fatal(str(e))
    finally:
        assert (
            summary_logger is not None
        ), "summary_logger is None in actuator_launcher finally block"
        try:
            if not controller.is_stopping:
                controller.stop()
        except Exception as e:
            summary_logger.error(
                f"Error while stopping actuator node '{controller.name}': error:{e}"
            )
        controller.terminated()
        # Log publications per mode
        for recorded_mode, count in publish_counter.items():
            log_value(
                value=count,
                prefix=f"{name}/total_{recorded_mode}_published",
                logger_type="summary",
            )
        summary_logger.info("Actuator node has been stopped.")
        gg.finish()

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
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.utils import align_to_period_grid, pick_detected_device

# Longest single sleep in the loop, bounding how often shutdown is re-checked.
_MAX_SLEEP_S = 1e-3  # 1 ms


def _resolve_actuator_port(config: dict[str, Any]) -> None:
    """On hardware, resolve the actuator's device when detection is requested.

    A hard-coded serial port renumbers across replugs, and a hard-coded Kvaser
    CAN channel index is unreliable when a virtual channel precedes the
    physical one. Both ``detect_port`` (serial: ``port``) and
    ``detect_channel`` (CAN: ``channel``) match the real device with no side
    effects. Sim ignores both (there is no real device).

    Raises:
        RuntimeError: If detection is requested but no controller is found.
    """
    wants_port = bool(config.get("detect_port"))
    wants_channel = bool(config.get("detect_channel"))
    if not (RUN_ON_HARDWARE and (wants_port or wants_channel)):
        return

    # hardware-only device drivers (serial/CAN); not importable in sim
    from flowgames.actuation.hw import (  # noqa: PLC0415
        ActuatorApisqueen,
        ActuatorMaxon,
        ActuatorMyActuator,
    )

    classes = {
        "Apisqueen": ActuatorApisqueen,
        "Maxon": ActuatorMaxon,
        "MyActuator": ActuatorMyActuator,
    }
    actuator_model = config.get("actuator_model")
    if not isinstance(actuator_model, str):
        raise ValueError(
            "actuator_model must be a string when detection is enabled."
        )
    cls = classes.get(actuator_model)
    if cls is None:
        return
    device = f"{actuator_model} controller"
    if wants_port:
        config["port"] = pick_detected_device(cls.detect_port(), device=device)
    if wants_channel:
        # detect_channel() lists channel indices physical-first.
        config["channel"] = int(
            pick_detected_device(cls.detect_channel(), device=device)
        )


def launch_actuator(  # noqa: PLR0912, PLR0915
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
    _resolve_actuator_port(config)
    actuator_config = get_actuator_config_from_dict(config)
    name = actuator_config.name
    mode = (
        actuator_config.actuation_mode
    )  # e.g. "speed", "current", or "position"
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
    assert (
        summary_logger is not None
    ), "summary_logger is None in actuator_launcher"
    assert (
        episodic_logger is not None
    ), "episodic_logger is None in actuator_launcher"

    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node '{name}'. "
            "Defaulting to current time.perf_counter()."
        )

    summary_logger.info(f"Starting actuator launcher for node '{name}'.")
    controller = ActuationController(
        actuator_config=actuator_config,
        network_config=network_config,
    )
    summary_logger.info(
        f"Actuation controller initialized.(hw={controller.actuator.hw},"
        f" mode={mode})"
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
            "sampling_hz must be > 0.0 when publish_feedback or log_feedback is"
            " enabled."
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
                f"Actuator node '{name}' must publish on exactly one topic,"
                f" other than the info topic '{info_topic}', but {len(topics)}"
                " publisher topics are configured."
            )

        topic: str = next(iter(topics))

        period = 1.0 / sampling_hz
        summary_logger.info(
            f"Actuator launcher started with publishing enabled: hw={hw},"
            f" topic='{topic}', sampling_hz={sampling_hz},"
            f" log_feedback={should_log}."
        )
    elif should_log:
        period = 1.0 / sampling_hz
        summary_logger.info(
            "Actuator launcher started with logging-only mode: "
            f"hw={hw}, sampling_hz={sampling_hz}."
        )
    else:
        summary_logger.info(
            "Actuator launcher started with publishing and logging disabled:"
            f" hw={hw}, mode={mode}."
        )

    # Sim-only: hand the feedback period to the backend so the periodic read
    # self-paces (sensor-paced; a stall cannot replay a burst). Hardware
    # ignores it -- it is paced by its bus I/O.
    if not hw and period > 0.0:
        controller.actuator.set_feedback_period(period)

    # send "ready" info message to environment
    info_msg = FlowGamesInfo(
        node_id=name,
        state="ready",
    )
    controller.publish(info_topic, info_msg.to_dict())

    now = time.perf_counter()
    anchor: float = run_start_time if run_start_time is not None else now
    # Align to the next publish deadline. With no publish/log schedule period
    # is 0, so there is no grid to align to -- the helper leaves the anchor
    # unchanged (a 0 step would otherwise spin forever).
    start_time: float = align_to_period_grid(anchor, now, period)
    delay: float = 0.0
    last_publish_time: float = time.perf_counter()

    try:
        with gg.GracefulShutdown() as g:

            while not controller.is_stopping and not g.stop:

                if not should_publish and not should_log:
                    time.sleep(_MAX_SLEEP_S)
                    continue

                time_elapsed = time.perf_counter() - start_time
                time_to_next = period * sample_counter + delay - time_elapsed
                if time_to_next > 0.0:
                    # Step toward the deadline in bounded chunks.
                    time.sleep(min(time_to_next, _MAX_SLEEP_S))
                    continue

                # Sim-only: block until the next feedback sample is due so the
                # loop is sensor-paced; missed ticks after a stall are dropped
                # (no catch-up burst). No-op on hardware (paced by bus I/O).
                controller.actuator.wait_for_next_feedback()

                # Mark the start of pure loop work (publish+log), after the
                # pacing wait, so logging back-pressure can be told apart from
                # a true loop freeze in dt_pub_feedback_s.
                loop_work_start = time.perf_counter()
                start_feedback_time = time.perf_counter()
                feedback: np.ndarray = np.asarray(
                    controller.actuator.get_feedback()
                )
                feedback_time = time.perf_counter() - start_feedback_time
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

                    # One timestamp for both the interval and the reset, so the
                    # measured period isn't shortened by the logging cost.
                    now_pub = time.perf_counter()
                    if should_log:
                        log_value(
                            value=now_pub - loop_work_start,
                            prefix=f"timing/{name}/loop_work_s",
                            logger_type="episodic",
                        )
                        log_value(
                            value=now_pub - last_publish_time,
                            prefix=f"timing/{name}/dt_pub_feedback_s",
                            logger_type="episodic",
                        )
                    last_publish_time = now_pub

                    # Track publications per mode
                    if current_mode not in publish_counter:
                        publish_counter[current_mode] = 0
                    publish_counter[current_mode] += 1

                sample_counter += 1

                # Simulated delay
                if (
                    should_publish
                    and (not hw)
                    and (sim_publish_delay_max_s > 0.0)
                ):
                    delay = np.random.uniform(
                        sim_publish_delay_min_s,
                        sim_publish_delay_max_s,
                    )
                    episodic_logger.info(
                        "Adding simulated publish delay"
                        f" U[{sim_publish_delay_min_s},"
                        f" {sim_publish_delay_max_s}] s"
                    )
                    if should_log:
                        log_value(
                            value=float(delay),
                            prefix=(
                                f"timing/{name}/{current_mode}_publish_delay_s"
                            ),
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
                f"Error while stopping actuator node '{controller.name}':"
                f" error:{e}"
            )
        controller.terminated()
        # The producer knows enqueue attempts; confirmed delivery is logged by
        # the transport health metrics per subscriber.
        for recorded_mode, count in publish_counter.items():
            log_value(
                value=count,
                prefix=f"{name}/total_{recorded_mode}_publish_attempts",
                logger_type="summary",
            )
        summary_logger.info("Actuator node has been stopped.")
        gg.finish()

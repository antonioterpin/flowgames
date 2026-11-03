"""Launcher for the Actuator node."""

import time
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class _FeedbackSettings:
    """Validated scheduling and output settings for actuator feedback."""

    name: str
    mode: str
    info_topic: str
    run_start_time: float | None
    hardware: bool
    publish: bool
    log: bool
    topic: str
    sampling_hz: float
    period: float
    delay_min_s: float
    delay_max_s: float


@dataclass
class _FeedbackRuntime:
    """Mutable counters and deadlines owned by one feedback loop."""

    start_time: float
    last_publish_time: float
    sample_counter: int = 0
    delay: float = 0.0
    publish_counter: dict[str, int] = field(default_factory=dict)


def _resolve_actuator_port(config: dict[str, Any]) -> None:
    """On hardware, resolve the actuator's device when detection is requested.

    A hard-coded serial port renumbers across replugs, and a hard-coded Kvaser
    CAN channel index is unreliable when a virtual channel precedes the
    physical one. Both ``detect_port`` (serial: ``port``) and
    ``detect_channel`` (CAN: ``channel``) match the real device with no side
    effects. Sim ignores both (there is no real device).

    Args:
        config: Mutable actuator configuration whose ``port`` or ``channel``
            is updated when automatic detection is enabled.

    Raises:
        ValueError: If detection is enabled without a string actuator model.
        RuntimeError: If detection is requested but no controller is found.
    """
    wants_port = bool(config.get("detect_port"))
    wants_channel = bool(config.get("detect_channel"))
    if not (RUN_ON_HARDWARE and (wants_port or wants_channel)):
        return

    # Load device drivers when hardware discovery is requested.
    from flowgames.actuation.apisqueen.hw import (  # noqa: PLC0415 - hardware discovery
        ActuatorApisqueen,
    )
    from flowgames.actuation.kstx06plus.hw import (  # noqa: PLC0415 - hardware discovery
        ActuatorKstx06Plus,
    )
    from flowgames.actuation.maxon.hw import (  # noqa: PLC0415 - hardware discovery
        ActuatorMaxon,
    )
    from flowgames.actuation.multielementwing.hw import (  # noqa: PLC0415 - hardware discovery
        ActuatorMultiElementWing,
    )
    from flowgames.actuation.myactuator.hw import (  # noqa: PLC0415 - hardware discovery
        ActuatorMyActuator,
    )

    classes = {
        "Apisqueen": ActuatorApisqueen,
        "KSTX06plus": ActuatorKstx06Plus,
        "Maxon": ActuatorMaxon,
        "MultiElementWing": ActuatorMultiElementWing,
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


def _feedback_topic(
    network_config: TinyNetworkConfig,
    *,
    node_name: str,
    info_topic: str,
) -> str:
    """Return the one configured feedback topic or raise on ambiguity.

    Args:
        network_config: TinyROS topology containing the node publishers.
        node_name: Actuator node whose feedback publisher is being selected.
        info_topic: Lifecycle topic to exclude from feedback candidates.

    Returns:
        The actuator's sole non-lifecycle publisher topic.

    Raises:
        ValueError: If no feedback topic or more than one candidate is
            configured.
    """
    publishers = network_config.get_publishers_for_node(node_name)
    topics = [topic for topic in publishers if topic != info_topic]
    if not topics:
        raise ValueError(
            f"Actuator node '{node_name}' is configured to publish "
            "but no publisher topic is configured for this node."
        )
    if len(topics) != 1:
        raise ValueError(
            f"Actuator node '{node_name}' must publish on exactly one topic, "
            f"other than the info topic '{info_topic}', but {len(topics)} "
            "publisher topics are configured."
        )
    return topics[0]


def _feedback_settings(
    config: dict[str, Any],
    controller: ActuationController,
    network_config: TinyNetworkConfig,
    summary_logger: gg.GogglesLogger,
) -> _FeedbackSettings:
    """Validate feedback configuration and report the selected mode.

    Args:
        config: Raw launcher configuration containing feedback scheduling and
            simulated-delay settings.
        controller: Initialized controller whose actuator supplies the runtime
            mode and hardware flag.
        network_config: TinyROS topology used to resolve the feedback topic.
        summary_logger: Logger used to report the selected output mode.

    Returns:
        Validated, normalized feedback-loop settings.

    Raises:
        ValueError: If the actuator lacks a hardware flag, scheduling values
            are invalid, or the publisher topology is ambiguous.
    """
    actuator_config = controller.actuator.config
    hardware_value = getattr(controller.actuator, "hw", None)
    if hardware_value is None:
        raise ValueError(
            "Actuator instance must have 'hw' attribute indicating "
            "whether running on hardware or simulation."
        )
    hardware = bool(hardware_value)
    publish = bool(config.get("publish_feedback", False))
    log = bool(config.get("log_feedback", True))
    sampling_hz = float(config.get("sampling_hz", 0.0))
    if (publish or log) and sampling_hz <= 0.0:
        raise ValueError(
            "sampling_hz must be > 0.0 when publish_feedback or log_feedback "
            "is enabled."
        )

    delay_min_s = float(config.get("sim_publish_delay_min_s", 0.0))
    delay_max_s = float(config.get("sim_publish_delay_max_s", 0.0))
    if not hardware and (delay_min_s < 0.0 or delay_max_s < 0.0):
        raise ValueError("sim_publish_delay_min_s/max_s must be >= 0.0")
    if not hardware and delay_max_s < delay_min_s:
        raise ValueError(
            "sim_publish_delay_max_s must be >= sim_publish_delay_min_s"
        )

    topic = (
        _feedback_topic(
            network_config,
            node_name=actuator_config.name,
            info_topic=actuator_config.info_topic,
        )
        if publish
        else ""
    )
    period = 1.0 / sampling_hz if publish or log else 0.0
    if publish:
        summary_logger.info(
            f"Actuator launcher started with publishing enabled: hw={hardware},"
            f" topic='{topic}', sampling_hz={sampling_hz}, log_feedback={log}."
        )
    elif log:
        summary_logger.info(
            "Actuator launcher started with logging-only mode: "
            f"hw={hardware}, sampling_hz={sampling_hz}."
        )
    else:
        summary_logger.info(
            "Actuator launcher started with publishing and logging disabled: "
            f"hw={hardware}, mode={actuator_config.actuation_mode}."
        )
    return _FeedbackSettings(
        name=actuator_config.name,
        mode=actuator_config.actuation_mode,
        info_topic=actuator_config.info_topic,
        run_start_time=config.get("run_start_time"),
        hardware=hardware,
        publish=publish,
        log=log,
        topic=topic,
        sampling_hz=sampling_hz,
        period=period,
        delay_min_s=delay_min_s,
        delay_max_s=delay_max_s,
    )


def _new_feedback_runtime(settings: _FeedbackSettings) -> _FeedbackRuntime:
    """Create counters aligned to the run-wide periodic grid.

    Args:
        settings: Validated settings containing the timing anchor and period.

    Returns:
        Fresh mutable state for one feedback loop.
    """
    now = time.perf_counter()
    anchor = now if settings.run_start_time is None else settings.run_start_time
    return _FeedbackRuntime(
        start_time=align_to_period_grid(anchor, now, settings.period),
        last_publish_time=now,
        publish_counter={settings.mode: 0},
    )


def _process_feedback_sample(
    controller: ActuationController,
    settings: _FeedbackSettings,
    runtime: _FeedbackRuntime,
) -> str:
    """Read, log, and optionally publish one paced feedback sample.

    Args:
        controller: Controller used to read and publish actuator feedback.
        settings: Validated output and logging settings.
        runtime: Mutable timing and publication counters to update.

    Returns:
        The actuator mode associated with the sampled feedback.
    """
    controller.actuator.wait_for_next_feedback()
    loop_work_start = time.perf_counter()
    feedback_started = time.perf_counter()
    feedback = np.asarray(controller.actuator.get_feedback())
    if settings.log:
        log_value(
            value=time.perf_counter() - feedback_started,
            prefix=f"timing/{settings.name}/get_feedback_s",
            logger_type="episodic",
        )

    current_mode = controller.actuator.mode
    if settings.log:
        log_value(
            value=feedback,
            prefix=f"{settings.name}/measured_{current_mode}",
            logger_type="episodic",
        )
    if not settings.publish:
        return current_mode

    controller.publish(settings.topic, feedback)
    published_at = time.perf_counter()
    if settings.log:
        log_value(
            value=published_at - loop_work_start,
            prefix=f"timing/{settings.name}/loop_work_s",
            logger_type="episodic",
        )
        log_value(
            value=published_at - runtime.last_publish_time,
            prefix=f"timing/{settings.name}/dt_pub_feedback_s",
            logger_type="episodic",
        )
    runtime.last_publish_time = published_at
    runtime.publish_counter[current_mode] = (
        runtime.publish_counter.get(current_mode, 0) + 1
    )
    return current_mode


def _next_simulated_delay(
    settings: _FeedbackSettings,
    current_mode: str,
    episodic_logger: gg.GogglesLogger,
) -> float:
    """Draw and log the next simulated feedback delay, when enabled.

    Args:
        settings: Validated hardware, publishing, and delay settings.
        current_mode: Actuator mode used to scope the timing metric.
        episodic_logger: Logger used to report simulated delay injection.

    Returns:
        The next non-negative delay in seconds, or zero when disabled.
    """
    if settings.hardware or not settings.publish or settings.delay_max_s <= 0.0:
        return 0.0
    delay = float(np.random.uniform(settings.delay_min_s, settings.delay_max_s))
    episodic_logger.info(
        "Adding simulated publish delay "
        f"U[{settings.delay_min_s}, {settings.delay_max_s}] s"
    )
    if settings.log:
        log_value(
            value=delay,
            prefix=f"timing/{settings.name}/{current_mode}_publish_delay_s",
            logger_type="episodic",
        )
    return delay


def _run_feedback_loop(
    controller: ActuationController,
    settings: _FeedbackSettings,
    runtime: _FeedbackRuntime,
    episodic_logger: gg.GogglesLogger,
) -> None:
    """Run the paced feedback loop until controller or process shutdown.

    Args:
        controller: Controller whose stop state gates the loop.
        settings: Validated pacing, publishing, and logging settings.
        runtime: Mutable deadlines, delay, and counters for this loop.
        episodic_logger: Logger passed to simulated-delay reporting.
    """
    with gg.GracefulShutdown() as shutdown:
        while not controller.is_stopping and not shutdown.stop:
            if not settings.publish and not settings.log:
                time.sleep(_MAX_SLEEP_S)
                continue
            elapsed = time.perf_counter() - runtime.start_time
            time_to_next = (
                settings.period * runtime.sample_counter
                + runtime.delay
                - elapsed
            )
            if time_to_next > 0.0:
                time.sleep(min(time_to_next, _MAX_SLEEP_S))
                continue
            current_mode = _process_feedback_sample(
                controller, settings, runtime
            )
            runtime.sample_counter += 1
            runtime.delay = _next_simulated_delay(
                settings, current_mode, episodic_logger
            )


def _stop_actuator_launcher(
    controller: ActuationController,
    settings: _FeedbackSettings,
    runtime: _FeedbackRuntime,
    summary_logger: gg.GogglesLogger,
) -> None:
    """Stop the controller, report counters, and publish termination.

    Args:
        controller: Controller to stop and mark as terminated.
        settings: Validated settings used to scope summary metrics.
        runtime: Runtime counters to emit before shutdown completes.
        summary_logger: Logger used for shutdown failures and completion.
    """
    try:
        if not controller.is_stopping:
            controller.stop()
    except Exception as error:
        summary_logger.error(
            f"Error while stopping actuator node '{controller.name}': "
            f"error:{error}"
        )
    controller.terminated()
    for recorded_mode, count in runtime.publish_counter.items():
        log_value(
            value=count,
            prefix=f"{settings.name}/total_{recorded_mode}_publish_attempts",
            logger_type="summary",
        )
    summary_logger.info("Actuator node has been stopped.")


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
    _resolve_actuator_port(config)
    actuator_config = get_actuator_config_from_dict(config)
    run_start_time = config.get("run_start_time")
    created_summary, created_episodic = create_component_loggers(
        name=actuator_config.name,
        first_episode_number=actuator_config.first_episode_number,
        run_start_time=run_start_time,
    )
    set_loggers(created_summary, created_episodic)
    summary_logger, episodic_logger = get_loggers()
    assert summary_logger is not None, "Actuator summary logger was not set."
    assert episodic_logger is not None, "Actuator episodic logger was not set."

    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node "
            f"'{actuator_config.name}'. "
            "Defaulting to current time.perf_counter()."
        )

    summary_logger.info(
        f"Starting actuator launcher for node '{actuator_config.name}'."
    )
    controller = ActuationController(
        actuator_config=actuator_config,
        network_config=network_config,
    )
    summary_logger.info(
        f"Actuation controller initialized.(hw={controller.actuator.hw},"
        f" mode={actuator_config.actuation_mode})"
    )
    settings = _feedback_settings(
        config, controller, network_config, summary_logger
    )

    # Sim-only: hand the feedback period to the backend so the periodic read
    # self-paces (sensor-paced; a stall cannot replay a burst). Hardware
    # ignores it -- it is paced by its bus I/O.
    if not settings.hardware and settings.period > 0.0:
        controller.actuator.set_feedback_period(settings.period)

    info_msg = FlowGamesInfo(
        node_id=settings.name,
        state="ready",
    )
    controller.publish(settings.info_topic, info_msg.to_dict())
    runtime = _new_feedback_runtime(settings)

    try:
        _run_feedback_loop(controller, settings, runtime, episodic_logger)
    except Exception as error:
        summary_logger.error(f"Exception in actuator launcher: {error}")
        controller.fatal(str(error))
    finally:
        _stop_actuator_launcher(controller, settings, runtime, summary_logger)
        gg.finish()

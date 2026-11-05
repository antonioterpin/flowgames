"""Launcher for the TorquePublisher node."""

import time
from typing import Any, Protocol

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.component import warn_unknown_config_keys
from flowgames.logging import (
    create_component_loggers,
    log_value,
    set_loggers,
)
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.torque.publisher import TorquePublisher
from flowgames.torque.torque_sensor import TorqueSensorConfig
from flowgames.utils import (
    POLLING_TIME_S,
    advance_periodic_deadline,
    align_to_period_grid,
)

# Upper bound (seconds) on how long startup waits for the first torque
# measurement before signalling ``fatal`` and shutting down. Overridable via
# the ``first_measurement_timeout_s`` config key.
DEFAULT_FIRST_MEASUREMENT_TIMEOUT_S = 10.0

# Keys consumed by this launcher (not the config dataclass). They
# legitimately appear in the same YAML block, so they must not be flagged
# as unknown/typo'd keys. ``detect_port`` is not listed: it is popped by
# ``_resolve_torque_port`` before the config is parsed.
_LAUNCHER_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "publish_torque",
        "log_torque",
        "sampling_hz",
        "measure_hz",
        "run_start_time",
        "first_measurement_timeout_s",
    }
)


def parse_torque_config(config: dict[str, Any]) -> TorqueSensorConfig:
    """Parse the launcher config, warning about keys nothing reads.

    Unknown keys (typos, or stale flat-config names) are silently dropped
    by ``PrettyConfig.from_config``, leaving the default in force;
    ``warn_unknown_config_keys`` names them instead.

    Args:
        config: The launcher config dict.

    Returns:
        TorqueSensorConfig: The parsed torque sensor configuration.
    """
    torque_config = TorqueSensorConfig.from_config(config)
    warn_unknown_config_keys(
        config,
        TorqueSensorConfig,
        scope="flowgames.torque.torque_sensor",
        subject="torque sensor",
        launcher_keys=_LAUNCHER_LEVEL_KEYS,
    )
    return torque_config


class _TorqueLoopPublisher(Protocol):
    """Publisher operations used by the periodic torque loop."""

    is_stopping: bool

    def get_torque(self) -> Any:
        """Return the latest filtered torque value."""

    def publish(self, topic: str, message: Any) -> object:
        """Publish one torque value."""


def _resolve_torque_port(config: dict[str, Any]) -> None:
    """On hardware, resolve the GSV amplifier's data port when requested.

    The GSV-3USB amp shares the ``/dev/ttyUSB*`` namespace with other FTDI
    serial devices (e.g. a Maxon EPOS), so a hard-coded index double-books a
    port. ``detect_port`` matches the amp by its USB identity with no side
    effects (it never opens a port). The ``detect_port`` flag is consumed here
    and never forwarded to :class:`TorqueSensorConfig`. Sim ignores it (there
    is no real device).

    Args:
        config: Mutable launcher config dict; ``port`` is set in place when a
            single amplifier is detected.

    Raises:
        RuntimeError: If detection is requested but no amplifier is found.
    """
    wants_port = bool(config.pop("detect_port", False))
    if not (RUN_ON_HARDWARE and wants_port):
        return

    # hardware-only device driver (serial); imported lazily to match the
    # actuator launcher and keep it off the sim import path.
    from flowgames.torque.gsv3.hw import TorqueSensorGSV  # noqa: PLC0415

    detected = TorqueSensorGSV.detect_port()
    if not detected:
        raise RuntimeError(
            "detect_port is set but no GSV torque amplifier was detected."
        )
    config["port"] = detected[0]


def _init_loggers(
    name: str, config: dict[str, Any]
) -> tuple[gg.GogglesLogger, gg.GogglesLogger]:
    """Create and register the general/episodic loggers for the node."""
    summary_logger, episodic_logger = create_component_loggers(
        name=name,
        first_episode_number=config["first_episode_number"],
        run_start_time=config.get("run_start_time"),
    )
    set_loggers(summary_logger, episodic_logger)
    return summary_logger, episodic_logger


def _resolve_rates(
    config: dict[str, Any], should_publish: bool, should_log: bool
) -> tuple[float, float]:
    """Validate and return ``(sampling_hz, measure_hz)``.

    ``measure_hz`` is forwarded to the sensor as ``int(measure_hz)`` (see
    ``TorquePublisher.startup``), so it must be a positive integer-valued
    number: ``50`` and ``50.0`` are accepted, ``0.5`` and ``1.9`` are
    rejected rather than silently truncated to ``0`` or ``1``.

    Raises:
        ValueError: If neither publishing nor logging is enabled, if a
            required rate is non-positive, or if ``measure_hz`` is not a
            positive integer-valued number.
    """
    if not should_publish and not should_log:
        raise ValueError(
            "Invalid torque config: both publish_torque and log_torque are "
            "disabled. Enable at least one to avoid a no-op node."
        )

    sampling_hz = float(config.get("sampling_hz", 0.0))
    if (should_publish or should_log) and sampling_hz <= 0.0:
        raise ValueError(
            "sampling_hz must be > 0.0 when publish_torque or log_torque "
            "is enabled."
        )

    measure_hz = float(config.get("measure_hz", sampling_hz))
    if measure_hz <= 0.0:
        raise ValueError("measure_hz must be > 0.0")
    if not measure_hz.is_integer():
        raise ValueError(
            "measure_hz must be a positive integer-valued number (the sensor "
            f"data rate is set via int(measure_hz)); got {measure_hz}."
        )

    return sampling_hz, measure_hz


def _resolve_publish_topic(
    network_config: TinyNetworkConfig, name: str, info_topic: str
) -> str:
    """Return the single data publisher topic for ``name``.

    Raises:
        ValueError: If the node has no data topic, or more than one.
    """
    pub = network_config.get_publishers_for_node(name)
    topics = [t for t in pub.keys() if t != info_topic]

    if not topics:
        raise ValueError(
            f"Torque node '{name}' must publish, but no publisher topic is "
            "configured for this node."
        )
    if len(topics) != 1:
        raise ValueError(
            f"Torque node '{name}' must publish on exactly one topic, other "
            f"than the info topic '{info_topic}', but {len(topics)} publisher "
            "topics are configured."
        )
    return next(iter(topics))


def _publish_loop(
    publisher: _TorqueLoopPublisher,
    name: str,
    topic: str,
    sampling_hz: float,
    run_start_time: float | None,
    should_publish: bool,
    should_log: bool,
) -> int:
    """Sample, optionally log and publish, until shutdown.

    A late cycle performs one current sample and drops missed slots. The next
    deadline is re-anchored one period after completion, so a stall never
    produces a catch-up burst.

    Returns:
        The number of publish attempts.
    """
    period = 1.0 / sampling_hz
    publish_counter = 0

    now = time.perf_counter()
    anchor = run_start_time if run_start_time is not None else now
    last_publish_time = align_to_period_grid(anchor, now, period)
    next_sample = last_publish_time + period

    with gg.GracefulShutdown() as g:
        while not publisher.is_stopping and not g.stop:
            now = time.perf_counter()
            if now >= next_sample:
                torque = publisher.get_torque()

                if should_log:
                    log_value(
                        value=torque,
                        prefix=f"{name}/torque_filtered",
                        logger_type="episodic",
                    )

                if should_publish:
                    publisher.publish(topic, torque)
                    publish_counter += 1

                completed_at = time.perf_counter()
                if should_publish and should_log:
                    log_value(
                        value=completed_at - last_publish_time,
                        prefix=f"timing/{name}/dt_pub_torque_s",
                        logger_type="episodic",
                    )
                if should_publish:
                    last_publish_time = completed_at
                next_sample = advance_periodic_deadline(
                    deadline=next_sample,
                    period=period,
                    completed_at=completed_at,
                )

            time.sleep(POLLING_TIME_S)  # avoid busy waiting

    return publish_counter


def launch_torque_sensor(
    config: dict[str, Any],
    _: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch the TorquePublisher node.

    Startup waits for the sensor's first measurement with a bounded timeout
    (``first_measurement_timeout_s``, default
    ``DEFAULT_FIRST_MEASUREMENT_TIMEOUT_S`` seconds). If no measurement
    arrives in time — e.g. an unplugged or misconfigured hardware sensor
    whose reads persistently fail — the node signals ``fatal`` and shuts
    down cleanly instead of blocking forever before ``ready()``.

    Args:
        config: User config dict (name, torque sensor params, etc). Relevant
            keys: ``sampling_hz``, ``measure_hz`` (positive integer-valued),
            ``publish_torque``, ``log_torque`` and
            ``first_measurement_timeout_s`` (positive, seconds).
        _: AgentsConfig (unused).
        network_config: TinyROS network config.
    """
    _resolve_torque_port(config)
    torque_config = parse_torque_config(config)
    name = torque_config.name
    info_topic = torque_config.info_topic
    run_start_time = config.get("run_start_time")

    summary_logger, _episodic_logger = _init_loggers(name, config)
    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node '{name}'. "
            "Defaulting to current time.perf_counter()."
        )

    should_publish = bool(config.get("publish_torque", True))
    should_log = bool(config.get("log_torque", True))
    sampling_hz, measure_hz = _resolve_rates(config, should_publish, should_log)

    first_measurement_timeout_s = float(
        config.get(
            "first_measurement_timeout_s", DEFAULT_FIRST_MEASUREMENT_TIMEOUT_S
        )
    )
    if first_measurement_timeout_s <= 0.0:
        raise ValueError("first_measurement_timeout_s must be > 0.0")

    topic = ""
    if should_publish:
        topic = _resolve_publish_topic(network_config, name, info_topic)
        summary_logger.info(
            f"Launching TorquePublisher node '{name}' with publishing "
            f"enabled on topic '{topic}', sampling_hz={sampling_hz}, "
            f"log_torque={should_log}."
        )
    else:
        summary_logger.info(
            f"Launching TorquePublisher node '{name}' in logging-only mode, "
            f"sampling_hz={sampling_hz}."
        )

    torque_publisher = TorquePublisher(
        torque_sensor_config=torque_config,
        network_config=network_config,
    )

    publish_counter = 0
    try:
        # Start the torque publisher (internal acquisition rate).
        torque_publisher.startup(measure_hz)

        # Bound the wait for the first measurement: a sensor whose reads
        # persistently fail would otherwise hang the node here forever,
        # before ready()/fatal(), stalling the readiness barrier silently.
        if not torque_publisher.wait_for_first_measurement(
            timeout=first_measurement_timeout_s
        ):
            summary_logger.error(
                f"Torque node '{name}' received no measurement within "
                f"{first_measurement_timeout_s}s of startup; signalling "
                "fatal and shutting down."
            )
            torque_publisher.fatal(
                "No torque measurement received within "
                f"{first_measurement_timeout_s}s of startup."
            )
        else:
            torque_publisher.ready()
            publish_counter = _publish_loop(
                torque_publisher,
                name,
                topic,
                sampling_hz,
                run_start_time,
                should_publish,
                should_log,
            )
    except Exception as e:
        summary_logger.error(f"Exception in torque sensor launcher: {e}")
        torque_publisher.fatal(str(e))
    finally:
        try:
            if not torque_publisher.is_stopping:
                torque_publisher.stop()
        except Exception as e:
            summary_logger.error(
                f"Error while stopping torque node "
                f"'{torque_publisher.name}': error:{e}"
            )
        torque_publisher.terminated()
        log_value(
            publish_counter,
            f"{name}/total_torque_publish_attempts",
            logger_type="summary",
        )
        summary_logger.info("Torque node has been stopped.")
        gg.finish()

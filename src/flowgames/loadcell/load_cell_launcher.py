"""Launcher for the load cell node."""

import time
from typing import Any, Protocol

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.component import warn_unknown_config_keys
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.publisher import LoadCellPublisher
from flowgames.logging import (
    create_component_loggers,
    log_value,
    set_loggers,
)
from flowgames.utils import (
    POLLING_TIME_S,
    advance_periodic_deadline,
    align_to_period_grid,
)

# Keys consumed by this launcher (not the config dataclass). They
# legitimately appear in the same YAML block, so they must not be flagged
# as unknown/typo'd keys.
_LAUNCHER_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "publish_forces",
        "log_forces",
        "sampling_hz",
        "run_start_time",
    }
)


def parse_load_cell_config(config: dict[str, Any]) -> LoadCellConfig:
    """Parse the launcher config, warning about keys nothing reads.

    Unknown keys (typos) are silently dropped by
    ``PrettyConfig.from_config``, leaving the default in force;
    ``warn_unknown_config_keys`` names them instead.

    Args:
        config: The launcher config dict.

    Returns:
        LoadCellConfig: The parsed load cell configuration.
    """
    load_cell_config = LoadCellConfig.from_config(config)
    warn_unknown_config_keys(
        config,
        LoadCellConfig,
        scope="flowgames.loadcell.load_cell",
        subject="load cell",
        launcher_keys=_LAUNCHER_LEVEL_KEYS,
    )
    return load_cell_config


class _LoadCellLoopNode(Protocol):
    """Node operations used by the periodic publish loop."""

    is_stopping: bool

    @property
    def is_taring(self) -> bool:
        """Whether a tare is under way."""
        ...

    def check_health(self) -> None:
        """Raise if the run can no longer trust the published value."""

    def get_forces(self) -> np.ndarray:
        """Return the latest good filtered ``[lift, drag]``."""
        ...

    def publish(self, topic: str, message: Any) -> object:
        """Publish one value."""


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


def _resolve_rate(
    config: dict[str, Any], should_publish: bool, should_log: bool
) -> float:
    """Validate and return ``sampling_hz``.

    Raises:
        ValueError: If neither publishing nor logging is enabled, or if
            ``sampling_hz`` is missing or non-positive.
    """
    if not should_publish and not should_log:
        raise ValueError(
            "Invalid load cell config: publish_forces and log_forces are "
            "both off. Enable at least one to avoid a no-op node."
        )
    sampling_hz = float(config.get("sampling_hz", 0.0))
    if sampling_hz <= 0.0:
        raise ValueError(
            "sampling_hz must be > 0.0 when publish_forces or log_forces is "
            "enabled."
        )
    return sampling_hz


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
            f"Load cell node '{name}' must publish, but no publisher topic is "
            "configured for this node."
        )
    if len(topics) != 1:
        raise ValueError(
            f"Load cell node '{name}' must publish on exactly one topic, other "
            f"than the info topic '{info_topic}', but {len(topics)} publisher "
            "topics are configured."
        )
    return next(iter(topics))


def _publish_loop(
    node: _LoadCellLoopNode,
    name: str,
    topic: str | None,
    sampling_hz: float,
    run_start_time: float | None,
    should_publish: bool,
    should_log: bool,
) -> int:
    """Check health, then log and publish ``[lift, drag]``, until shutdown.

    Health is checked on every tick, so a driver fault or a node gone
    silent ends the run at once. Nothing is logged or published while a
    tare is under way. A late cycle performs one current sample and drops
    missed slots, so a stall never produces a catch-up burst.

    Returns:
        The number of publish attempts.

    Raises:
        RuntimeError: When the node's health check fails.
    """
    period = 1.0 / sampling_hz
    publish_counter = 0

    now = time.perf_counter()
    anchor = run_start_time if run_start_time is not None else now
    last_publish_time = align_to_period_grid(anchor, now, period)
    next_sample = last_publish_time + period

    with gg.GracefulShutdown() as g:
        while not node.is_stopping and not g.stop:
            now = time.perf_counter()
            if now >= next_sample:
                node.check_health()
                if not node.is_taring:
                    forces = node.get_forces()
                    if should_log:
                        log_value(
                            value=forces,
                            prefix=f"{name}/forces_mn",
                            logger_type="episodic",
                        )
                    if should_publish and topic is not None:
                        node.publish(topic, forces)
                        publish_counter += 1

                completed_at = time.perf_counter()
                if should_publish and should_log:
                    log_value(
                        value=completed_at - last_publish_time,
                        prefix=f"timing/{name}/dt_pub_forces_s",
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


def launch_load_cell(
    config: dict[str, Any],
    _: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch the load cell node for a whole run.

    The node opens the load cell, tares (unless ``tare_at_startup`` is off)
    and signals ``ready()``; then every ``1/sampling_hz`` its health is
    checked and ``[lift, drag]`` in mN is published and logged. Every
    failure ends in ``fatal`` with its reason and a clean stop. A load cell
    that will not open is reported by the node itself, which signals
    ``fatal`` and ``terminated()`` before this returns.

    Args:
        config: User config dict (name, load cell params, etc). Launcher
            keys: ``sampling_hz``, ``publish_forces``, ``log_forces`` and
            ``run_start_time``.
        _: AgentsConfig (unused).
        network_config: TinyROS network config.
    """
    load_cell_config = parse_load_cell_config(config)
    name = load_cell_config.name
    run_start_time = config.get("run_start_time")

    summary_logger, _episodic_logger = _init_loggers(name, config)
    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node '{name}'. "
            "Defaulting to current time.perf_counter()."
        )

    should_publish = bool(config.get("publish_forces", True))
    should_log = bool(config.get("log_forces", True))
    sampling_hz = _resolve_rate(config, should_publish, should_log)

    topic = None
    if should_publish:
        topic = _resolve_publish_topic(
            network_config, name, load_cell_config.info_topic
        )
    summary_logger.info(
        f"Launching the load cell node '{name}' (topic {topic}, "
        f"sampling_hz={sampling_hz}, log_forces={should_log})."
    )

    try:
        node = LoadCellPublisher(
            load_cell_config, network_config, topic=topic, log_forces=should_log
        )
    except Exception as e:
        summary_logger.error(f"Load cell node '{name}' could not start: {e}")
        gg.finish()
        return

    publish_counter = 0
    try:
        node.startup()
        node.ready()
        publish_counter = _publish_loop(
            node,
            name,
            topic,
            sampling_hz,
            run_start_time,
            should_publish,
            should_log,
        )
    except Exception as e:
        summary_logger.error(f"Exception in the load cell launcher: {e}")
        node.fatal(str(e))
    finally:
        # stop() is idempotent, so it runs even after an env "stop": the
        # load cell, and with it the bus lock, is always released.
        try:
            node.stop()
        except Exception as e:
            summary_logger.error(
                f"Error while stopping load cell node '{node.name}': {e}"
            )
        node.terminated()
        log_value(
            publish_counter,
            f"{name}/total_forces_publish_attempts",
            logger_type="summary",
        )
        summary_logger.info("Load cell node has been stopped.")
        gg.finish()

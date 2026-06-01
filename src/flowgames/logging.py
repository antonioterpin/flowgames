"""Logging utilities for FlowGames components."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import goggles as gg
import numpy as np
from numpy.typing import NDArray

from flowgames.settings import DEBUG

general_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None
logging_state: LoggingState
LogValue = NDArray[np.generic] | int | float | np.number


@dataclass
class LoggingState:
    """Thread-safe logging state for FlowGames components.

    The elements of this class are intended to be updated
    in a thread-safe manner during training and evaluation.
    Use the `lock` attribute to synchronize access.

    Attributes:
        general_step: Current general step count.
        episodic_step: Current episodic step count.
        lock: Threading lock for synchronizing access.
    """

    general_step: int = 0
    episodic_step: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    episode_number: int = 0
    name: str = ""  # Component name for logging context
    general_start_time: float | None = None
    episode_start_time: float | None = None
    episodic_enabled: bool = True


# Initialize logging_state
logging_state = LoggingState()


def create_component_loggers(
    *,
    name: str,
    first_episode_number: int,
    run_start_time: float | None = None,
) -> tuple[gg.GogglesLogger, gg.GogglesLogger]:
    """Create general and episodic Goggles loggers for a FlowGames component.

    This follows the standard FlowGames naming convention:

        - flowgames.general.<name>
        - flowgames.episode{first_episode_number}.<name>

    Args:
        name:
            Component / node name (e.g. "motor1", "propeller_0").
        first_episode_number:
            First episode index.
        run_start_time:
            Monotonic timestamp used as custom-step origin for general logs.
            If omitted, the current ``time.perf_counter()`` is used.

    Returns:
        (general_logger, episodic_logger)
    """
    with logging_state.lock:
        logging_state.episode_number = first_episode_number
        logging_state.name = name
        logging_state.general_start_time = (
            run_start_time
            if run_start_time is not None
            else time.perf_counter()
        )
        logging_state.episode_start_time = None
        logging_state.episodic_enabled = False

    general_logger = gg.get_logger(
        f"flowgames.general.{name}",
        scope=f"flowgames.general.{name}",
        with_metrics=True,
        config_wandb={"node_id": name, "type": "summary"},
    )

    episodic_logger = gg.get_logger(
        f"flowgames.episode{first_episode_number}.{name}",
        scope=f"flowgames.episode{first_episode_number}.{name}",
        with_metrics=True,
        config_wandb={"node_id": name, "type": "episodes"},
    )

    gg.attach(
        gg.ConsoleHandler(
            name="flowgames.console",
            level=gg.DEBUG if DEBUG else gg.INFO,
        ),
        scopes=["flowgames"],
    )
    return general_logger, episodic_logger


def stop_episode_logging(*, create_next_logger: bool = True) -> None:
    """Disable episodic logging and optionally create the next logger."""
    with logging_state.lock:
        logging_state.episodic_enabled = False
        logging_state.episode_start_time = None
        logging_state.episodic_step = 0
        if not create_next_logger:
            return
        new_episode_number = logging_state.episode_number + 1
        new_name = logging_state.name
        logging_state.episode_number = new_episode_number

    global episodic_logger
    episodic_logger = gg.get_logger(
        f"flowgames.episode{new_episode_number}.{new_name}",
        scope=f"flowgames.episode{new_episode_number}.{new_name}",
        with_metrics=True,
        config_wandb={"node_id": new_name, "type": "episodes"},
    )


def start_episode_logging(
    *,
    episode_start_time: float,
) -> None:
    """Enable episodic logging and set the custom-step origin time."""
    with logging_state.lock:
        logging_state.episodic_enabled = True
        logging_state.episode_start_time = float(episode_start_time)


def get_loggers() -> tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
    """Get the general and episodic Goggles loggers for FlowGames.

    Returns:
        Tuple of (general_logger, episodic_logger).
    """
    return general_logger, episodic_logger


def set_loggers(
    general_log: gg.GogglesLogger,
    episodic_log: gg.GogglesLogger,
) -> None:
    """Set the general and episodic Goggles loggers for FlowGames.

    Args:
        general_log: general Goggles logger.
        episodic_log: Episodic Goggles logger.
    """
    global general_logger, episodic_logger
    general_logger = general_log
    episodic_logger = episodic_log


def log_value(
    value: LogValue,
    prefix: str,
    logger_type: Literal["general", "episodic"],
    custom_step: dict[str, Any] | None = None,
) -> None:
    """Log a value to Goggles logger with appropriate handling based on type.

    Args:
        value: Value to log (scalar, 1D/2D/3D array).
        prefix: Prefix for the log topic.
        logger_type: "general" or "episodic" to select the logger.
        custom_step: Optional dict of custom step values to include in the log.
    """
    if "/" in prefix:
        name, topic = prefix.split("/", 1)
    else:
        name, topic = prefix, ""

    now = time.perf_counter()
    with logging_state.lock:
        if logger_type == "general":
            logger = general_logger
            step = logging_state.general_step
            logging_state.general_step += 1
            if custom_step is None:
                start_time = logging_state.general_start_time
                assert (
                    start_time is not None
                ), "General start time must be set by design"
                custom_step = {"time": now - start_time}
        elif logger_type == "episodic":
            if not logging_state.episodic_enabled:
                return
            logger = episodic_logger
            step = logging_state.episodic_step
            logging_state.episodic_step += 1
            if custom_step is None:
                start_time = logging_state.episode_start_time
                assert (
                    start_time is not None
                ), "Episode start time must be set by design"
                custom_step = {"time": now - start_time}
        else:
            raise ValueError(f"Unknown logger_type: {logger_type}")
        if logger is None:
            return  # No logger set, skip logging
        if custom_step is not None:
            logger.dictionary(
                name=name,
                data={topic: value},
                step=step,
                custom_step=custom_step,
            )
            return
        logger.dictionary(
            name=name,
            data={topic: value},
            step=step,
        )

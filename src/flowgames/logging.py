"""Logging utilities for FlowGames components."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import goggles as gg
import numpy as np
from numpy.typing import NDArray

from flowgames.settings import DEBUG

logging_state: LoggingState
LogValue = NDArray[np.generic] | int | float | np.number

#: Name of the one console handler FlowGames attaches. goggles keys handlers
#: by this string alone, so it doubles as the global dedup key (see
#: ``attach_console``).
CONSOLE_HANDLER_NAME = "flowgames.console"

#: Root of the scope tree full payloads (camera images, flow fields) go to
#: when they should stay out of W&B: the environment's W&B handler listens to
#: ``flowgames`` only, while a run's local storage listens to both trees (see
#: :func:`log_payload`).
PAYLOAD_SCOPE = "flowgames_payloads"


@dataclass
class LoggingState:
    """Thread-safe logging state for FlowGames components.

    The elements of this class are intended to be updated
    in a thread-safe manner during training and evaluation.
    Use the `lock` attribute to synchronize access.

    Attributes:
        summary_step: Current general step count.
        episodic_step: Current episodic step count.
        lock: Threading lock for synchronizing access.
    """

    summary_step: int = 0
    episodic_step: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    episode_number: int = 0
    name: str = ""  # Component name for logging context
    summary_start_time: float | None = None
    episode_start_time: float | None = None
    episodic_enabled: bool = True
    summary_logger: gg.GogglesLogger | None = None
    episodic_logger: gg.GogglesLogger | None = None
    # Loggers on the PAYLOAD_SCOPE tree, by scope, created on first use.
    payload_loggers: dict[str, gg.GogglesLogger] = field(default_factory=dict)


# Initialize logging_state
logging_state = LoggingState()


def attach_console(*, scopes: Sequence[str] = ("flowgames",)) -> None:
    """Attach the FlowGames console handler to the goggles transport.

    This is the single place a console handler may be configured -- every
    entry point (nodes, experiments, diagnostics) calls it instead of building
    its own. goggles identifies handlers by name alone, globally across every
    process sharing the socket, and the first attach of a given name wins: a
    later handler carrying the same name is dropped, config and all. So a name
    that differs between call sites duplicates console output, and a level that
    differs silently fixes the verbosity of the whole machine according to
    whichever process attached first. Routing every attach through here keeps
    the handler byte-identical, which makes that dedup a harmless no-op.

    For the same reason the level is not a parameter: it always follows
    ``flowgames.settings.DEBUG`` (``FLOWGAMES_DEBUG``), so the environment
    variable stays meaningful no matter which call site attaches first.

    Scopes are *not* part of the dedup key -- goggles adds them to the handler
    on every attach -- so widening them is safe and takes effect even when the
    handler itself is deduplicated.

    Args:
        scopes: Scope trees the console handler subscribes to. Defaults to the
            whole ``flowgames`` tree; pass a wider list to also cover another
            root (e.g. ``experiments``).
    """
    gg.attach(
        gg.ConsoleHandler(
            name=CONSOLE_HANDLER_NAME,
            level=gg.DEBUG if DEBUG else gg.INFO,
        ),
        scopes=list(scopes),
    )


def create_component_loggers(
    *,
    name: str,
    first_episode_number: int,
    run_start_time: float | None = None,
) -> tuple[gg.GogglesLogger, gg.GogglesLogger]:
    """Create summary and episodic Goggles loggers for a FlowGames component.

    This follows the standard FlowGames naming convention:

        - flowgames.summary.<name>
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
        (summary_logger, episodic_logger)
    """
    with logging_state.lock:
        logging_state.payload_loggers.clear()
        logging_state.episode_number = first_episode_number
        logging_state.name = name
        logging_state.summary_start_time = (
            run_start_time
            if run_start_time is not None
            else time.perf_counter()
        )
        logging_state.episode_start_time = None
        logging_state.episodic_enabled = False

    summary_logger = gg.get_logger(
        f"flowgames.summary.{name}",
        scope=f"flowgames.summary.{name}",
        with_metrics=True,
        config_wandb={"node_id": name, "type": "summary"},
    )

    episodic_logger = gg.get_logger(
        f"flowgames.episode{first_episode_number}.{name}",
        scope=f"flowgames.episode{first_episode_number}.{name}",
        with_metrics=True,
        config_wandb={"node_id": name, "type": "episodes"},
    )

    attach_console()
    return summary_logger, episodic_logger


def stop_episode_logging(*, create_next_logger: bool = True) -> None:
    """Mark the episode complete, disable logging and rotate its logger."""
    with logging_state.lock:
        if (
            logging_state.episodic_enabled
            and logging_state.episodic_logger is not None
        ):
            now = time.monotonic()
            logging_state.episodic_logger.dictionary(
                name=logging_state.name,
                data={"episode_end_s": now},
                step=logging_state.episodic_step,
                custom_step={"monotonic_s": now},
            )
        logging_state.episodic_enabled = False
        logging_state.episode_start_time = None
        logging_state.episodic_step = 0
        scope = (
            f"{PAYLOAD_SCOPE}.episode{logging_state.episode_number}."
            f"{logging_state.name}"
        )
        logging_state.payload_loggers.pop(scope, None)
        if not create_next_logger:
            return
        new_episode_number = logging_state.episode_number + 1
        new_name = logging_state.name
        logging_state.episode_number = new_episode_number

    next_logger = gg.get_logger(
        f"flowgames.episode{new_episode_number}.{new_name}",
        scope=f"flowgames.episode{new_episode_number}.{new_name}",
        with_metrics=True,
        config_wandb={"node_id": new_name, "type": "episodes"},
    )
    with logging_state.lock:
        logging_state.episodic_logger = next_logger


def start_episode_logging(
    *,
    episode_start_time: float,
) -> None:
    """Enable episodic logging and set the custom-step origin time."""
    with logging_state.lock:
        logging_state.episodic_enabled = True
        logging_state.episode_start_time = float(episode_start_time)


def episode_elapsed_s() -> float | None:
    """Seconds since the current episode started, None between episodes.

    Returns:
        The time since the ``episode_start_time`` the environment sent with
        ``start_episode``, or None while no episode is running.
    """
    with logging_state.lock:
        start_time = logging_state.episode_start_time
        if not logging_state.episodic_enabled or start_time is None:
            return None
    return time.perf_counter() - start_time


def get_loggers() -> tuple[gg.GogglesLogger | None, gg.GogglesLogger | None]:
    """Get the summary and episodic Goggles loggers for FlowGames.

    Returns:
        Tuple of (summary_logger, episodic_logger).
    """
    with logging_state.lock:
        return logging_state.summary_logger, logging_state.episodic_logger


def set_loggers(
    general_log: gg.GogglesLogger,
    episodic_log: gg.GogglesLogger,
) -> None:
    """Set the summary and episodic Goggles loggers for FlowGames.

    Args:
        general_log: general Goggles logger.
        episodic_log: Episodic Goggles logger.
    """
    with logging_state.lock:
        logging_state.summary_logger = general_log
        logging_state.episodic_logger = episodic_log


def log_payload(
    value: NDArray[np.generic],
    prefix: str,
    kind: Literal["image", "vector_field"],
    logger_type: Literal["summary", "episodic"] = "episodic",
    *,
    wandb: bool = True,
) -> None:
    """Log a full tensor payload as a typed goggles event.

    Unlike :func:`log_value`, which wraps everything in a metric dictionary,
    this emits the payload as the matching goggles event type -- ``image``
    for a 2D frame, ``vector_field`` for an ``(H, W, 2)`` field -- so the
    attached handlers persist it as data (the local storage writes images as
    image files and fields as raw arrays; W&B shows renderings). Step
    bookkeeping is shared with :func:`log_value`: one step per emission on
    the component's scope. Episodic names include ``/episode<N>`` because
    storage builds filenames from the name and step, without the scope.
    This keeps earlier payloads when the step counter resets.

    Args:
        value: The payload tensor.
        prefix: Base event name (e.g. ``"vision/image1"``). The active
            episode suffix is added automatically for episodic payloads.
        kind: Which goggles event type to emit.
        logger_type: "summary" or "episodic" to select the logger.
        wandb: Emit on the component's own ``flowgames`` scope, which W&B
            receives. When False the payload goes to the matching scope
            under :data:`PAYLOAD_SCOPE` instead (same step sequence), which
            only handlers attached to that tree -- a run's local storage --
            record.
    """
    now = time.perf_counter()
    with logging_state.lock:
        if logger_type == "summary":
            logger = logging_state.summary_logger
            step = logging_state.summary_step
            logging_state.summary_step += 1
            start_time = logging_state.summary_start_time
            assert (
                start_time is not None
            ), "General start time must be set by design"
        else:
            if not logging_state.episodic_enabled:
                return
            prefix = f"{prefix}/episode{logging_state.episode_number}"
            logger = logging_state.episodic_logger
            step = logging_state.episodic_step
            logging_state.episodic_step += 1
            start_time = logging_state.episode_start_time
            assert (
                start_time is not None
            ), "Episode start time must be set by design"
        if logger is None:
            return  # No logger set, skip logging
        if not wandb:
            logger = _payload_logger(logger_type)
        emit = logger.image if kind == "image" else logger.vector_field
        emit(
            value,
            step=step,
            name=prefix,
            custom_step={"time": now - start_time},
        )


def _payload_logger(
    logger_type: Literal["summary", "episodic"],
) -> gg.GogglesLogger:
    """The :data:`PAYLOAD_SCOPE` twin of the component's current logger.

    Called with ``logging_state.lock`` held.

    Args:
        logger_type: "summary" or "episodic" to select the logger.

    Returns:
        The logger on ``flowgames_payloads.summary.<name>`` or
        ``flowgames_payloads.episode<N>.<name>``, created on first use.
    """
    period = (
        "summary"
        if logger_type == "summary"
        else f"episode{logging_state.episode_number}"
    )
    scope = f"{PAYLOAD_SCOPE}.{period}.{logging_state.name}"
    logger = logging_state.payload_loggers.get(scope)
    if logger is None:
        logger = gg.get_logger(scope, scope=scope, with_metrics=True)
        logging_state.payload_loggers[scope] = logger
    return logger


def log_value(
    value: LogValue,
    prefix: str,
    logger_type: Literal["summary", "episodic"],
    custom_step: dict[str, Any] | None = None,
) -> None:
    """Log a value to Goggles logger with appropriate handling based on type.

    Args:
        value: Value to log (scalar, 1D/2D/3D array).
        prefix: Prefix for the log topic.
        logger_type: "summary" or "episodic" to select the logger.
        custom_step: Optional dict of custom step values to include in the log.
    """
    if "/" in prefix:
        name, topic = prefix.split("/", 1)
    else:
        name, topic = prefix, ""

    now = time.perf_counter()
    with logging_state.lock:
        if logger_type == "summary":
            logger = logging_state.summary_logger
            step = logging_state.summary_step
            logging_state.summary_step += 1
            if custom_step is None:
                start_time = logging_state.summary_start_time
                assert (
                    start_time is not None
                ), "General start time must be set by design"
                custom_step = {"time": now - start_time}
        elif logger_type == "episodic":
            if not logging_state.episodic_enabled:
                return
            logger = logging_state.episodic_logger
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

"""Launcher for the ImagePublisher camera node.

Tutorial / how to configure publishing and logging
--------------------------------------------------

This launcher runs camera acquisition and computes image/flow/seeding streams.
The scheduling is controlled by per-stream ``sampling_hz`` frequencies.

Rules:
    - ``sampling_hz`` is a dict keyed by ``image``, ``flow``,
        ``seeding_density``.
    - ``publish`` is a dict of booleans per stream (network output).
    - ``log`` is a dict of booleans per stream (metrics output).
    - ``log_full_s`` is a dict with optional periods in seconds
        for full payload logging of ``image`` and ``flow``.
    - ``log_full_wandb`` (default True) sends those payloads to W&B too;
        False keeps them on the ``flowgames_payloads`` scope tree, which only
        a run's local storage records.
    - For image and flow, ``log`` means min/mean/max statistics.
    - A stream is considered active if it is either published or logged.
        Active streams must have a frequency specified in ``sampling_hz``.

Config keys used by this launcher:
    - sampling_hz (dict[str, float]):
            Per-stream sampling frequencies in Hz. Each stream is scheduled
            independently according to its frequency. A stream must appear here
            if it is either published or logged.
    - publish (dict[str, bool], optional):
            Per-stream log flags. For ``image`` and ``flow``, logging records
            summary statistics (min/mean/max) for each channel rather than the
            full payload. For ``seeding_density``, the payload value itself is
            logged.
    - log (dict[str, bool], optional):
            Per-stream log flags. For ``image`` and ``flow``, logging records
            summary statistics (min/mean/max) for each channel rather than the
            full payload. For ``seeding_density``, the payload value itself is
            logged.
    - log_full_s (dict[str, float | None], optional):
            Full payload logging periods in seconds for ``image`` and ``flow``.
            When enabled, the full tensor is logged periodically in addition to
            the statistics recorded by ``log``.

            The interval is checked after the corresponding stream has been
            computed and logged, so the effective logging time depends on the
            stream's ``sampling_hz``. As a result, the actual logging time may
            be slightly larger than the configured period and is aligned with
            the stream sampling schedule.

            A late log writes one current payload and re-anchors one full
            interval after completion. Missed payloads are not replayed.

            Use ``null`` / ``None`` to disable full payload logging.
    - log_full_wandb (bool, optional):
            Whether the full payloads also reach W&B (default True). False
            emits them on the ``flowgames_payloads`` scope tree, which only
            handlers attached to it (a run's local storage) record.
    - log_full_at_s (dict[str, float | None], optional):
            For ``image``: a time into each episode, in seconds, at which
            one full image is logged, besides any periodic ``log_full_s``.
            The first fresh frame at or after it is logged, named by the
            episode, so a run's storage keeps it as
            ``images/<name>/0007.<format>`` (a pair's frames as
            ``0007_image1`` and ``0007_image2``). ``null`` disables it.
    - log_full_format (str, optional):
            The full images' file format: ``png`` (default), ``jpg`` or
            ``jpeg``.
    - image_topic / flow_topic / seeding_density_topic:
            Output topics for published streams.
    - first_image_pair_timeout_s (float, optional):
            Maximum startup wait for initial frames. A timeout reports a fatal
            lifecycle state and flushes the logs.
    - first_image_optional (bool, optional):
            False (the default) makes a camera with no first grab by
            ``first_image_pair_timeout_s``, or whose acquisition worker
            exits first, fatal. True logs a warning and lets startup complete.
            The node uses frames as they become available.
    - frames_per_grab (int, optional):
            Number of frames per acquisition: a pair for flow and seeding
            estimation, or a single frame for image logging.

Example configuration
---------------------
config = {
    "name": "flowgames.vision.publisher",          # required launcher name
    # Command topic for start/stop/episode commands.
    "command_topic": "/vision/command",
    "info_topic": "/info",                        # node lifecycle/status topic
    "sampling_hz": {
        # Image acquisition/publish-log rate.
        "image": 20.0,
        # Flow computation/publish-log rate.
        "flow": 30.0,
        # Seeding computation/publish-log rate.
        "seeding_density": 5.0,
    },
    "publish": {
        # Publish image pair to image_topic.
        "image": True,
        # Publish flow tensor to flow_topic.
        "flow": True,
        # Publish seeding density to seeding_density_topic.
        "seeding_density": False,
    },
    "log": {
        "image": True,                              # log image min/mean/max
        "flow": True,                               # log flow x/y min/mean/max
        "seeding_density": True,                    # log seeding density
    },
    "log_full_s": {
        # Full image payload logging every 1 second (None to disable).
        "image": 1.0,
        # Full flow payload logging disabled.
        "flow": None,
    },
    # Keep the full payloads out of W&B (local storage only).
    "log_full_wandb": False,
    "image_topic": "/vision/images",              # output topic for images
    "flow_topic": "/vision/flow",                 # output topic for flow
    # Output topic for seeding density.
    "seeding_density_topic": "/vision/seeding_density",
}
"""

import gc
import os
import time
from collections.abc import Callable
from typing import Any, Protocol

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesInfo
from flowgames.logging import (
    create_component_loggers,
    log_payload,
    log_value,
    logging_state,
    set_loggers,
)
from flowgames.transport import (
    LIFECYCLE_DELIVERY_TIMEOUT_S,
    wait_for_delivery,
)
from flowgames.utils import (
    POLLING_TIME_S,
    advance_periodic_deadline,
    align_to_period_grid,
)
from flowgames.vision.utils import (
    ensure_shape,
    input_checks,
    log_array_stats,
    resolve_stream_controls,
)

DEFAULT_FIRST_IMAGE_PAIR_TIMEOUT_S = 60.0


class _InitialImagePublisher(Protocol):
    """Publisher surface used by the bounded first-image barrier."""

    stopping: bool

    def get_images(self) -> tuple[np.ndarray | None, ...]: ...

    def camera_worker_alive(self) -> bool: ...

    def camera_worker_error(self) -> str | None: ...

    def last_acquisition_error(self) -> str | None: ...


def _wait_for_initial_images(
    publisher: _InitialImagePublisher,
    *,
    node_name: str,
    timeout_s: float,
    shutdown_requested: Callable[[], bool],
    logger: gg.GogglesLogger,
    now: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    optional: bool = False,
) -> tuple[np.ndarray, ...] | None:
    """Wait for initial frames while monitoring worker health and shutdown.

    Returns a tuple of acquired frames, an empty tuple after an optional
    startup failure, or None when shutdown interrupts startup.
    """
    started = now()
    deadline = started + timeout_s
    last_log_time = -float("inf")

    while True:
        elapsed = now() - started
        if shutdown_requested() or publisher.stopping:
            logger.info(
                f"Camera node '{node_name}' stopped while waiting for its "
                f"first frames after {elapsed:.2f}s."
            )
            return None

        images = publisher.get_images()
        frames = tuple(image for image in images if image is not None)
        if frames and len(frames) == len(images):
            logger.info("Initial frames acquired; sending ready " "signal.")
            return frames

        worker_alive = publisher.camera_worker_alive()
        worker_error = publisher.camera_worker_error()
        acquisition_error = publisher.last_acquisition_error()
        if not worker_alive:
            message = (
                f"Camera node '{node_name}' initial image worker exited "
                f"after {elapsed:.2f}s (alive={worker_alive}, "
                f"worker_error={worker_error!r}, "
                f"last_acquisition_error={acquisition_error!r})."
            )
            if optional:
                return _carry_on_without_frames(message, logger)
            logger.error(message)
            raise RuntimeError(message)

        current = now()
        if current >= deadline:
            elapsed = current - started
            message = (
                f"Camera node '{node_name}' timed out waiting for its first "
                f"frames after {elapsed:.2f}s (budget={timeout_s:.2f}s, "
                f"worker_alive={worker_alive}, "
                f"worker_error={worker_error!r}, "
                f"last_acquisition_error={acquisition_error!r})."
            )
            if optional:
                return _carry_on_without_frames(message, logger)
            logger.error(message)
            raise RuntimeError(message)

        if current - last_log_time >= 1.0:
            logger.info(
                "Waiting for initial frames "
                f"(elapsed={elapsed:.2f}s, worker_alive={worker_alive}, "
                f"last_acquisition_error={acquisition_error!r})..."
            )
            last_log_time = current
        sleep(POLLING_TIME_S)


def _carry_on_without_frames(
    message: str, logger: gg.GogglesLogger
) -> tuple[np.ndarray, ...]:
    """Warn that an optional camera gave no first grab, and carry on.

    Args:
        message: Why there is no first grab.
        logger: The node's logger.

    Returns:
        No frames: an empty grab.
    """
    logger.warning(message)
    return ()


def _publish_lifecycle_info(
    publisher: Any,
    *,
    topic: str,
    message: FlowGamesInfo,
    logger: gg.GogglesLogger,
) -> None:
    """Publish lifecycle state without allowing cleanup to wait forever."""
    try:
        delivery = wait_for_delivery(
            publisher.publish(topic, message.to_dict()),
            timeout_s=LIFECYCLE_DELIVERY_TIMEOUT_S,
            logger=logger,
            context=f"camera {message.state} state",
        )
        if delivery.failed > 0 or delivery.timed_out > 0:
            logger.error(
                f"Camera lifecycle state '{message.state}' was not delivered "
                f"to every subscriber: completed={delivery.completed}, "
                f"failed={delivery.failed}, timed_out={delivery.timed_out}."
            )
        if hasattr(publisher, "_transport"):
            publisher.log_transport_health(force=True)
    except Exception as e:
        logger.error(
            f"Failed to publish camera lifecycle state '{message.state}': {e}"
        )


def _publish_reference_flow(
    publisher: Any,
    flow: np.ndarray,
    reference_config: dict[str, Any],
    *,
    sequence: int,
    started_at: float,
) -> bool:
    """Publish a compact episode-stamped field and persist its raw payload.

    The first row is [episode seconds, image-pair sequence]; remaining rows
    are flow vectors in native row-major order. Configured diagnostics are
    optional scalar reductions. No packet from before the episode is emitted.
    """
    with logging_state.lock:
        epoch = logging_state.episode_start_time
    if epoch is None or started_at < epoch:
        return False
    packet = np.concatenate(
        (
            [started_at - epoch, float(sequence)],
            flow.ravel(),
        )
    ).reshape(-1, 2)
    # log_payload adds the episode suffix under the logging-state lock.
    log_payload(
        value=flow,
        prefix=f"{publisher.name}/reference_flow",
        kind="vector_field",
        logger_type="episodic",
        wandb=publisher.config.get("log_full_wandb", True),
    )
    diagnostics = reference_config.get("diagnostics")
    if diagnostics is not None:
        for metric, value in diagnostics(packet).items():
            log_value(
                value=float(value),
                prefix=f"{publisher.name}/reference/{metric}",
                logger_type="episodic",
            )
    publisher.publish(reference_config["topic"], packet)
    return True


def _as_uint8_pair(image_pair: np.ndarray) -> np.ndarray:
    """Store a camera pair as 8-bit pixels, as the hardware camera gives.

    Simulated frames are floating point on the same 0-255 scale; casting
    them keeps every stored pair at one byte per pixel.
    """
    if image_pair.dtype == np.uint8:
        return image_pair
    return np.clip(np.rint(image_pair), 0, 255).astype(np.uint8)


def _log_full_payloads_if_due(
    *,
    stream: str,
    payloads: tuple[tuple[Any, str, str], ...],
    now: float,
    full_log_periods: dict[str, float],
    next_full_log: dict[str, float],
    wandb: bool = True,
    format: str = "png",
    episode_active: bool = True,
) -> bool:
    """Record due episode payloads and drop accumulated deadline debt."""
    deadline = next_full_log.get(stream)
    if not episode_active or deadline is None or now < deadline:
        return False

    for value, prefix, kind in payloads:
        log_payload(
            value=value,
            prefix=prefix,
            kind=kind,  # type: ignore[arg-type]  (literal from call sites)
            wandb=wandb,
            format=format,
        )
    next_full_log[stream] = advance_periodic_deadline(
        deadline=deadline,
        period=full_log_periods[stream],
        completed_at=time.perf_counter(),
    )
    return True


def _full_image_payloads(
    name: str, image_pair: np.ndarray
) -> tuple[tuple[np.ndarray, str, str], ...]:
    """The full images a grab logs, one per frame.

    Args:
        name: The node's name, the images' prefix.
        image_pair: The grab's frames stacked on the last axis: two for a
            pair, one for a camera with ``frames_per_grab`` 1.

    Returns:
        ``(image, name, kind)`` per frame: ``<name>/image1`` and
        ``<name>/image2`` for a pair, ``<name>/image`` for one frame.
    """
    if image_pair.shape[-1] == 1:
        return ((image_pair[..., 0], f"{name}/image", "image"),)
    return (
        (image_pair[..., 0], f"{name}/image1", "image"),
        (image_pair[..., 1], f"{name}/image2", "image"),
    )


def _episode_image_payloads(
    name: str, image_pair: np.ndarray, episode: int
) -> tuple[tuple[np.ndarray, str, str], ...]:
    """An episode's full images, named by the episode (four digits).

    Args:
        name: The node's name, the images' folder in a run's storage.
        image_pair: The grab's frames stacked on the last axis.
        episode: The episode's number.

    Returns:
        ``(image, name, kind)`` per frame: ``<name>/0007`` for one frame,
        ``<name>/0007_image1`` and ``<name>/0007_image2`` for a pair.
    """
    stem = f"{name}/{episode:04d}"
    if image_pair.shape[-1] == 1:
        return ((image_pair[..., 0], stem, "image"),)
    return (
        (image_pair[..., 0], f"{stem}_image1", "image"),
        (image_pair[..., 1], f"{stem}_image2", "image"),
    )


def _log_episode_payloads_if_due(
    *,
    stream: str,
    payloads: tuple[tuple[Any, str, str], ...],
    episode: int,
    acquired_at: float | None,
    episode_start_time: float | None,
    at_s: dict[str, float | None],
    logged_episodes: dict[str, int],
    wandb: bool = True,
    format: str = "png",
) -> bool:
    """Log a stream's full payloads once an episode, at ``at_s`` into it.

    Storage names each file by its payload (``<name>/0007.jpg``).
    The first fresh frame at or after the scheduled time is logged.

    Args:
        stream: The stream the payloads are of.
        payloads: ``(value, name, kind)`` per payload.
        episode: The current episode's number.
        acquired_at: First frame's acquisition time on ``perf_counter``.
        episode_start_time: Episode start on the same clock, None between
            episodes.
        at_s: The time into each episode to log at, per stream.
        logged_episodes: The last episode logged, per stream; updated.
        wandb: Whether the payloads also reach W&B.
        format: The images' file format.

    Returns:
        Whether the payloads were logged.
    """
    log_at = at_s.get(stream)
    if (
        log_at is None
        or acquired_at is None
        or episode_start_time is None
        or acquired_at < episode_start_time + log_at
        or logged_episodes.get(stream) == episode
    ):
        return False
    for value, prefix, kind in payloads:
        log_payload(
            value=value,
            prefix=prefix,
            kind=kind,  # type: ignore[arg-type]  (literal from call sites)
            wandb=wandb,
            format=format,
            with_step=False,
        )
    logged_episodes[stream] = episode
    return True


# The real-time loop owns coupled deadlines and per-frame buffers in one scope;
# keeping that state local makes missed-slot and fresh-frame behavior explicit.
def _default_sim_pacing(config: dict) -> None:
    """Pace an unconfigured simulated camera at the image publish rate.

    A simulated camera self-paces pair generation; without a configured
    rate it follows the image publish rate, so the pipeline stays
    sensor-paced. A hardware camera carries no ``sim_config`` and is
    unaffected. An explicit ``frame_rate`` wins.

    Args:
        config: The launcher config, edited in place.
    """
    sim_config = config.get("camera_config", {}).get("sim_config")
    if isinstance(sim_config, dict) and "sampling_hz" in config:
        sim_config.setdefault(
            "frame_rate", float(dict(config["sampling_hz"]).get("image", 0.0))
        )


def _estimator_input_shape(
    config: dict, camera: object, prefix: str
) -> tuple[int, int]:
    """One estimator's input frame: explicit config values, else the camera.

    Args:
        config: The launcher config.
        camera: The selected camera backend, which knows its frame.
        prefix: The estimator's config-key prefix (``flow`` or ``seeding``).

    Returns:
        The ``(height, width)`` the estimator preprocesses frames to.
    """
    return (
        int(config.get(f"{prefix}_input_height") or camera.height),  # type: ignore[attr-defined]
        int(config.get(f"{prefix}_input_width") or camera.width),  # type: ignore[attr-defined]
    )


def _fresh_due_streams(
    *,
    now: float,
    sequence: int,
    next_publish: dict[str, float],
    last_sequences: dict[str, int],
) -> list[str]:
    """Return due streams that have not consumed this camera pair.

    Deadlines can diverge after a stall. An image-only update must not
    consume the pair on behalf of flow or seeding density.
    """
    return [
        stream
        for stream, deadline in next_publish.items()
        if now >= deadline and sequence != last_sequences[stream]
    ]


def launch_camera(  # noqa: PLR0912, PLR0915 - cohesive stream scheduler
    config: dict[str, Any],
    _: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch ImagePublisher node and run until stop signal.

    Args:
        config: User config dict (camera, laser, topics, etc).
        _: AgentsConfig (unused).
        network_config: TinyROS network config.
    """
    # Input checks
    input_checks(config, network_config)

    # Get device configuration after validation
    preallocate = config.get("preallocate", True)
    preallocate_fraction = config.get("preallocate_fraction", None)
    gpu = config.get("gpu", 0)

    # Set XLA memory configuration
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = str(preallocate).lower()
    if preallocate_fraction is not None:
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(preallocate_fraction)

    # Set CUDA device
    if gpu == -1:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    # Lazy import JAX and ImagePublisher: must run after CUDA_VISIBLE_DEVICES
    # is set above, else JAX grabs the wrong/all GPUs at import.
    import jax  # noqa: PLC0415 - must follow CUDA device selection
    import jax.numpy as jnp  # noqa: PLC0415 - same initialization constraint

    # ImagePublisher imports JAX, so loading it earlier has the same GPU hazard.
    from flowgames.vision.publisher import (  # noqa: PLC0415
        ImagePublisher,
    )

    name = config["name"]
    info_topic = config["info_topic"]
    run_start_time = config.get("run_start_time")

    summary_logger, episodic_logger = create_component_loggers(
        name=name,
        first_episode_number=config["first_episode_number"],
        run_start_time=run_start_time,
    )
    set_loggers(summary_logger, episodic_logger)

    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node '{name}'. "
            "Defaulting to current time.perf_counter()."
        )

    # Create random key for publisher
    key = jax.random.PRNGKey(config.get("seed", 0))

    # Get the topics to publish from config
    image_topic: str = config.get("image_topic", "")
    flow_topic: str = config.get("flow_topic", "")
    reference_flow = config.get("reference_flow")
    seeding_density_topic: str = config.get("seeding_density_topic", "")
    (
        publish_enabled,
        log_enabled,
        log_full_s,
        stream_active,
    ) = resolve_stream_controls(config)
    log_full_wandb = bool(config.get("log_full_wandb", True))
    log_full_format = str(config.get("log_full_format", "png"))
    log_full_at_s: dict[str, float | None] = dict(
        config.get("log_full_at_s", {})
    )
    logged_episodes: dict[str, int] = {}

    pub_images = stream_active["image"]
    pub_flow = stream_active["flow"]
    pub_seeding_density = stream_active["seeding_density"]
    summary_logger.info(
        f"Camera launcher for node '{name}' configuration: "
        f"publish={publish_enabled}, log={log_enabled}, "
        f"log_full_s={log_full_s} (W&B: {log_full_wandb}), "
        "image/flow stats logging=min/mean/max."
    )

    _default_sim_pacing(config)

    # Create and start the image publisher
    image_publisher = ImagePublisher(
        name=name,
        network_config=network_config,
        config=config,
        pub_images=pub_images,
        pub_flow=pub_flow,
        pub_seeding_density=pub_seeding_density,
        autostart=True,
        key=key,
    )

    # Estimator input shapes: explicit config values win; the default is the
    # frame the selected camera delivers.
    flow_input_height, flow_input_width = _estimator_input_shape(
        config, image_publisher.camera, "flow"
    )
    seeding_input_height, seeding_input_width = _estimator_input_shape(
        config, image_publisher.camera, "seeding"
    )

    # Log and start the publishing loop
    summary_logger.info("Starting ImagePublisher node.")

    # Sampling schedule keys expected in config.
    # Example:
    #   config["sampling_hz"] = {"image": 30.0, "flow": 15.0,
    #                             "seeding_density": 1.0}
    sampling_hz: dict[str, float] = dict(config["sampling_hz"])

    # Optional: downsize the PUBLISHED image pair (as (H, W)). The flow
    # estimator keeps using the full-resolution frames; a smaller published
    # message stays under the bus large-message throughput limit, so
    # subscribers keep up at the full sampling rate. None = full resolution.
    image_display_shape: tuple[int, int] | None = None
    _disp = config.get("image_display_shape")
    if _disp is not None:
        image_display_shape = (int(_disp[0]), int(_disp[1]))

    # Keep only active streams in schedule (publish or log)
    for stream in ["image", "flow", "seeding_density"]:
        if not stream_active[stream]:
            sampling_hz.pop(stream, None)

    # Validate and build timers
    now0 = time.perf_counter()
    periods: dict[str, float] = {}
    next_publish: dict[str, float] = {}
    publish_counters: dict[str, int] = {}
    last_publish: dict[str, float] = {}
    full_log_periods: dict[str, float] = {}
    next_full_log: dict[str, float] = {}

    # Use run_start_time to synchronize with other components
    start_time = run_start_time if run_start_time is not None else now0

    for key, hz in sampling_hz.items():
        hz_f = float(hz)
        period = 1.0 / hz_f
        periods[key] = period
        # Synchronize initial next_publish to run_start_time
        next_publish[key] = align_to_period_grid(start_time, now0, period)
        publish_counters[key] = 0
        last_publish[key] = now0

    for stream in ("image", "flow"):
        interval_s = log_full_s.get(stream)
        if interval_s is not None:
            full_log_periods[stream] = float(interval_s)
            next_full_log[stream] = now0 + float(interval_s)

    # Supervise the acquisition worker before announcing readiness. This block
    # has its own shutdown context because the main publishing loop starts only
    # after the first pair exists.
    first_pair_timeout_s = float(
        config.get(
            "first_image_pair_timeout_s",
            DEFAULT_FIRST_IMAGE_PAIR_TIMEOUT_S,
        )
    )
    startup_failed = False
    initial_pair: tuple[np.ndarray, ...] | None = None
    try:
        with gg.GracefulShutdown() as startup_shutdown:
            initial_pair = _wait_for_initial_images(
                image_publisher,
                node_name=name,
                timeout_s=first_pair_timeout_s,
                shutdown_requested=lambda: startup_shutdown.stop,
                logger=summary_logger,
                optional=bool(config.get("first_image_optional", False)),
            )
    except Exception as e:
        startup_failed = True
        summary_logger.error(f"Exception during camera startup: {e}")
        _publish_lifecycle_info(
            image_publisher,
            topic=info_topic,
            message=FlowGamesInfo(
                node_id=name,
                state="fatal",
                error_message=str(e),
            ),
            logger=summary_logger,
        )

    if startup_failed or initial_pair is None:
        try:
            if not image_publisher.stopping:
                image_publisher.stop()
        except Exception as e:
            summary_logger.error(
                f"Error while stopping camera node '{name}' after startup: {e}"
            )
        if not startup_failed:
            _publish_lifecycle_info(
                image_publisher,
                topic=info_topic,
                message=FlowGamesInfo(node_id=name, state="terminated"),
                logger=summary_logger,
            )
        try:
            image_publisher.shutdown()
        except Exception as e:
            summary_logger.error(
                f"Error while closing camera transport after startup: {e}"
            )
        summary_logger.info("Camera node startup cleanup complete.")
        gg.finish()
        return

    _publish_lifecycle_info(
        image_publisher,
        topic=info_topic,
        message=FlowGamesInfo(node_id=name, state="ready"),
        logger=summary_logger,
    )
    # Poll interval while waiting for the next fresh pair: a fraction of the
    # fastest stream period -- short enough to catch frames promptly, but long
    # enough to yield the CPU/GIL to the grab worker.
    gate_sleep_s = min(periods.values()) / 10.0
    last_sequences = {stream: -1 for stream in periods}

    # Freeze + disable GC; the per-frame churn is cycle-free, so no collect.
    gc.collect()
    gc.freeze()
    gc.disable()
    launcher_failed = False
    try:
        with gg.GracefulShutdown() as g:
            while not image_publisher.stopping and not g.stop:
                now = time.perf_counter()
                # Each stream consumes each atomic pair snapshot at most once.
                seq, images, acquired_at = image_publisher.get_image_snapshot()
                due_topics = _fresh_due_streams(
                    now=now,
                    sequence=seq,
                    next_publish=next_publish,
                    last_sequences=last_sequences,
                )
                if not due_topics:
                    time.sleep(gate_sleep_s)
                    continue

                frames = tuple(image for image in images if image is not None)
                if len(frames) < len(images):
                    summary_logger.debug("Failed to get images from camera.")
                    time.sleep(POLLING_TIME_S)
                    continue
                # A single-frame camera has no flow or seeding density
                # (input_checks), so the pair names below serve pairs only.
                image1, image2 = frames[0], frames[-1]

                if "image" in due_topics:
                    # One channel per frame of the grab: 2 for a pair.
                    image_pair = np.stack(frames, axis=-1)

                    if publish_enabled["image"]:
                        summary_logger.debug("Publishing images.")
                        start_publish_images = time.perf_counter()
                        # target_shape downsizes the published pair (flow uses
                        # the full-resolution image1/image2 above); None
                        # publishes at full resolution.
                        image_publisher.publish_images(
                            topic=image_topic,
                            image_pair=image_pair,
                            target_shape=image_display_shape,
                        )
                        time_after_publish = time.perf_counter()
                        log_value(
                            value=float(
                                time_after_publish - start_publish_images
                            ),
                            prefix=f"timing/{name}/publish_images_fn_time_s",
                            logger_type="episodic",
                        )
                        log_value(
                            value=time_after_publish - last_publish["image"],
                            prefix=f"timing/{name}/dt_pub_img_s",
                            logger_type="episodic",
                        )
                        publish_counters["image"] += 1
                        last_publish["image"] = time_after_publish

                    if log_enabled["image"]:
                        log_array_stats(
                            array=image_pair,
                            prefix=f"{name}/image",
                            timing_prefix=(
                                f"timing/{name}/images_stats_compute_time_s"
                            ),
                            channel_names=("1", "2")[: image_pair.shape[-1]],
                        )
                    # Local storage keeps each pair as one raw uint8 array:
                    # PNG encoding cannot keep up with the 30 Hz camera.
                    _log_full_payloads_if_due(
                        stream="image",
                        payloads=(
                            _full_image_payloads(name, image_pair)
                            if log_full_wandb or image_pair.shape[-1] == 1
                            else (
                                (
                                    _as_uint8_pair(image_pair),
                                    f"{name}/image_pair",
                                    "vector_field",
                                ),
                            )
                        ),
                        now=now,
                        full_log_periods=full_log_periods,
                        next_full_log=next_full_log,
                        wandb=log_full_wandb,
                        format=log_full_format,
                        episode_active=logging_state.episode_start_time
                        is not None,
                    )
                    episode = image_publisher.episode_number
                    _log_episode_payloads_if_due(
                        stream="image",
                        payloads=_episode_image_payloads(
                            name, image_pair, episode
                        ),
                        episode=episode,
                        acquired_at=acquired_at,
                        episode_start_time=logging_state.episode_start_time,
                        at_s=log_full_at_s,
                        logged_episodes=logged_episodes,
                        wandb=log_full_wandb,
                        format=log_full_format,
                    )

                    # Advance on-grid when timely; after a stall, drop missed
                    # slots and resume one period after completion. Acquisition
                    # remains decoupled in the grab worker.
                    next_publish["image"] = advance_periodic_deadline(
                        deadline=next_publish["image"],
                        period=periods["image"],
                        completed_at=time.perf_counter(),
                    )

                # Per-frame preparation state. Reset it so a future branch
                # change cannot reuse arrays prepared for an earlier frame.
                flow_image1_jax = None
                flow_image2_jax = None
                seeding_image1_jax = None
                seeding_image2_jax = None

                if "flow" in due_topics or "seeding_density" in due_topics:
                    assert image1 is not None, (
                        "image1 is None when trying to compute flow or seeding"
                        " density"
                    )
                    assert image2 is not None, (
                        "image2 is None when trying to compute flow or seeding"
                        " density"
                    )
                    start_moving_to_device = time.perf_counter()

                    same_input_shape = (
                        "flow" in due_topics
                        and "seeding_density" in due_topics
                        and flow_input_width == seeding_input_width
                        and flow_input_height == seeding_input_height
                    )

                    if same_input_shape:
                        shared_image1 = ensure_shape(
                            image1,
                            target_height=flow_input_height,
                            target_width=flow_input_width,
                        )
                        shared_image2 = ensure_shape(
                            image2,
                            target_height=flow_input_height,
                            target_width=flow_input_width,
                        )
                        shared_image1_jax = jax.device_put(
                            shared_image1.astype(jnp.float32)
                        )
                        shared_image2_jax = jax.device_put(
                            shared_image2.astype(jnp.float32)
                        )
                        flow_image1_jax = shared_image1_jax
                        flow_image2_jax = shared_image2_jax
                        seeding_image1_jax = shared_image1_jax
                        seeding_image2_jax = shared_image2_jax
                    else:
                        if "flow" in due_topics:
                            flow_image1 = ensure_shape(
                                image1,
                                target_height=flow_input_height,
                                target_width=flow_input_width,
                            )
                            flow_image2 = ensure_shape(
                                image2,
                                target_height=flow_input_height,
                                target_width=flow_input_width,
                            )
                            flow_image1_jax = jax.device_put(
                                flow_image1.astype(jnp.float32)
                            )
                            flow_image2_jax = jax.device_put(
                                flow_image2.astype(jnp.float32)
                            )
                        if "seeding_density" in due_topics:
                            seeding_image1 = ensure_shape(
                                image1,
                                target_height=seeding_input_height,
                                target_width=seeding_input_width,
                            )
                            seeding_image2 = ensure_shape(
                                image2,
                                target_height=seeding_input_height,
                                target_width=seeding_input_width,
                            )
                            seeding_image1_jax = jax.device_put(
                                seeding_image1.astype(jnp.float32)
                            )
                            seeding_image2_jax = jax.device_put(
                                seeding_image2.astype(jnp.float32)
                            )
                    log_value(
                        value=float(
                            time.perf_counter() - start_moving_to_device
                        ),
                        prefix=f"timing/{name}/images_to_GPU_time_s",
                        logger_type="episodic",
                    )

                if "flow" in due_topics:
                    summary_logger.debug("Computing and publishing flow.")
                    assert (
                        flow_image1_jax is not None
                    ), "flow_image1_jax is None when trying to compute flow"
                    assert (
                        flow_image2_jax is not None
                    ), "flow_image2_jax is None when trying to compute flow"
                    start_computing_flow = time.perf_counter()
                    flow_epoch = logging_state.episode_start_time
                    flow_jax = image_publisher.compute_flow(
                        flow_image1_jax, flow_image2_jax
                    )
                    log_value(
                        value=float(time.perf_counter() - start_computing_flow),
                        prefix=f"timing/{name}/flow_compute_time_s",
                        logger_type="episodic",
                    )
                    start_moving_flow_to_cpu = time.perf_counter()
                    flow = np.asarray(jax.device_get(flow_jax))
                    log_value(
                        value=float(
                            time.perf_counter() - start_moving_flow_to_cpu
                        ),
                        prefix=f"timing/{name}/flow_to_CPU_time_s",
                        logger_type="episodic",
                    )

                    flow = image_publisher.filter_flow(
                        flow, episode_start_time=flow_epoch
                    )
                    if reference_flow:
                        _publish_reference_flow(
                            image_publisher,
                            flow,
                            reference_flow,
                            sequence=seq,
                            started_at=start_computing_flow,
                        )
                    if log_enabled["flow"]:
                        log_array_stats(
                            array=flow,
                            prefix=f"{name}/flow",
                            timing_prefix=(
                                f"timing/{name}/flow_stats_compute_time_s"
                            ),
                            channel_names=("x", "y"),
                        )
                        # A routing estimator's (ART of PIV) member per flow,
                        # and its router's score per member (the logits, for
                        # a classification router): a small margin marks an
                        # undecided choice.
                        choice = image_publisher.flow_choice()
                        if choice is not None:
                            log_value(
                                value=float(choice),
                                prefix=f"{name}/flow/choice",
                                logger_type="episodic",
                            )
                        logits = image_publisher.flow_logits()
                        for member, logit in enumerate(
                            [] if logits is None else logits
                        ):
                            log_value(
                                value=float(logit),
                                prefix=f"{name}/flow/logit_{member}",
                                logger_type="episodic",
                            )
                    _log_full_payloads_if_due(
                        stream="flow",
                        payloads=((flow, f"{name}/flow", "vector_field"),),
                        now=now,
                        full_log_periods=full_log_periods,
                        next_full_log=next_full_log,
                        wandb=log_full_wandb,
                        episode_active=logging_state.episode_start_time
                        is not None,
                    )
                    if publish_enabled["flow"]:
                        start_publish_flow = time.perf_counter()
                        image_publisher.publish_flow(
                            topic=flow_topic,
                            flow=flow,
                        )
                        image_publisher.publish_flow_diagnostics(
                            flow_image1_jax, flow_image2_jax, flow
                        )
                        time_after_publish = time.perf_counter()
                        log_value(
                            value=float(
                                time_after_publish - start_publish_flow
                            ),
                            prefix=f"timing/{name}/publish_flow_fn_time_s",
                            logger_type="episodic",
                        )
                        log_value(
                            value=time_after_publish - last_publish["flow"],
                            prefix=f"timing/{name}/dt_pub_flow_s",
                            logger_type="episodic",
                        )
                        publish_counters["flow"] += 1
                        last_publish["flow"] = time_after_publish
                    next_publish["flow"] = advance_periodic_deadline(
                        deadline=next_publish["flow"],
                        period=periods["flow"],
                        completed_at=time.perf_counter(),
                    )

                if "seeding_density" in due_topics:
                    summary_logger.debug(
                        "Computing and publishing seeding density."
                    )
                    assert seeding_image1_jax is not None, (
                        "seeding_image1_jax is None when trying to compute"
                        " seeding density"
                    )
                    assert seeding_image2_jax is not None, (
                        "seeding_image2_jax is None when trying to compute"
                        " seeding density"
                    )
                    start_computing_seeding_density = time.perf_counter()
                    seeding_density_jax = (
                        image_publisher.compute_seeding_density(
                            seeding_image1_jax, seeding_image2_jax
                        )
                    )
                    log_value(
                        value=float(
                            time.perf_counter()
                            - start_computing_seeding_density
                        ),
                        prefix=f"timing/{name}/seeding_density_compute_time_s",
                        logger_type="episodic",
                    )
                    start_moving_seeding_density_to_cpu = time.perf_counter()
                    seeding_density = np.asarray(
                        jax.device_get(seeding_density_jax)
                    )
                    log_value(
                        value=float(
                            time.perf_counter()
                            - start_moving_seeding_density_to_cpu
                        ),
                        prefix=f"timing/{name}/seeding_density_to_CPU_time_s",
                        logger_type="episodic",
                    )
                    if log_enabled["seeding_density"]:
                        log_value(
                            value=seeding_density,
                            prefix=f"{name}/seeding_density",
                            logger_type="episodic",
                        )
                    if publish_enabled["seeding_density"]:
                        start_publish_seeding = time.perf_counter()
                        image_publisher.publish_seeding_density(
                            topic=seeding_density_topic,
                            seeding_density=seeding_density,
                        )
                        time_after_publish = time.perf_counter()
                        log_value(
                            value=float(
                                time_after_publish - start_publish_seeding
                            ),
                            prefix=f"timing/{name}/publish_seeding_density_fn_time_s",
                            logger_type="episodic",
                        )
                        log_value(
                            value=time_after_publish
                            - last_publish["seeding_density"],
                            prefix=f"timing/{name}/dt_pub_seed_s",
                            logger_type="episodic",
                        )
                        publish_counters["seeding_density"] += 1
                        last_publish["seeding_density"] = time_after_publish
                    next_publish["seeding_density"] = advance_periodic_deadline(
                        deadline=next_publish["seeding_density"],
                        period=periods["seeding_density"],
                        completed_at=time.perf_counter(),
                    )

                for stream in due_topics:
                    last_sequences[stream] = seq

    except Exception as e:
        launcher_failed = True
        assert (
            summary_logger is not None
        ), "summary_logger is None in camera_launcher exception handler"
        summary_logger.error(f"Exception in camera launcher: {e}")
        _publish_lifecycle_info(
            image_publisher,
            topic=info_topic,
            message=FlowGamesInfo(
                node_id=name,
                state="fatal",
                error_message=str(e),
            ),
            logger=summary_logger,
        )
    finally:
        # Restore default GC behavior for clean shutdown, and sweep once to
        # reclaim anything that may have accumulated while GC was disabled.
        gc.unfreeze()
        gc.enable()
        gc.collect()
        assert (
            summary_logger is not None
        ), "summary_logger is None in camera_launcher finally block"
        try:
            if not image_publisher.stopping:
                image_publisher.stop()
        except Exception as e:
            summary_logger.error(
                f"Error while stopping camera node '{image_publisher.name}':"
                f" error:{e}"
            )
        if not launcher_failed:
            _publish_lifecycle_info(
                image_publisher,
                topic=info_topic,
                message=FlowGamesInfo(node_id=name, state="terminated"),
                logger=summary_logger,
            )
        try:
            image_publisher.shutdown()
        except Exception as e:
            summary_logger.error(f"Error while closing camera transport: {e}")
        for key, count in publish_counters.items():
            if not publish_enabled.get(key, False):
                continue
            log_value(
                count,
                f"{name}/total_{key}_publish_attempts",
                logger_type="summary",
            )
        summary_logger.info("Camera node has been stopped.")
        gg.finish()

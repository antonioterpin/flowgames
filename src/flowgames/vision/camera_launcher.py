"""Launcher for the ImagePublisher camera node.

Tutorial / how to configure publishing and logging
--------------------------------------------------

This launcher runs camera acquisition and computes image/flow/seeding streams.
The scheduling is controlled by per-stream ``sampling_hz`` frequencies.

Rules:
    - ``sampling_hz`` is a dict keyed by ``image``, ``flow``, ``seeding_density``.
    - ``publish`` is a dict of booleans per stream (network output).
    - ``log`` is a dict of booleans per stream (metrics output).
    - ``log_full_s`` is a dict with optional periods in seconds
        for full payload logging of ``image`` and ``flow``.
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

            Use ``null`` / ``None`` to disable full payload logging.
    - image_topic / flow_topic / seeding_density_topic:
            Output topics for published streams.

Example configuration
---------------------
config = {
    "name": "flowgames.vision.publisher",          # required launcher name
    "command_topic": "/vision/command",           # command topic for start/stop/episode commands
    "info_topic": "/info",                        # node lifecycle/status topic
    "sampling_hz": {
        "image": 20.0,                              # image acquisition/publish-log rate
        "flow": 30.0,                               # flow computation/publish-log rate
        "seeding_density": 5.0,                     # seeding computation/publish-log rate
    },
    "publish": {
        "image": True,                              # publish image pair to image_topic
        "flow": True,                               # publish flow tensor to flow_topic
        "seeding_density": False,                   # publish seeding density to seeding_density_topic
    },
    "log": {
        "image": True,                              # log image min/mean/max
        "flow": True,                               # log flow x/y min/mean/max
        "seeding_density": True,                    # log seeding density payload
    },
    "log_full_s": {
        "image": 1.0,                               # full image payload logging every 1 second (None to disable)
        "flow": None,                               # full flow payload logging disabled
    },
    "image_topic": "/vision/images",              # output topic for images
    "flow_topic": "/vision/flow",                 # output topic for flow
    "seeding_density_topic": "/vision/seeding_density",  # output topic for seeding density
}
"""

import gc
import os
import time
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesInfo
from flowgames.logging import (
    create_component_loggers,
    get_loggers,
    log_value,
    set_loggers,
)
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.utils import POLLING_TIME_S
from flowgames.vision.utils import (
    ensure_shape,
    input_checks,
    log_array_stats,
    resolve_stream_controls,
)


def _resolve_laser_port(config: dict[str, Any]) -> None:
    """On hardware, resolve the laser's serial port when detection is requested.

    A hard-coded port renumbers across replugs, so it silently points at the
    wrong device (the camera then never triggers and no images are produced).
    Sim has no laser, so detection is skipped. Mirrors the diagnostic
    dashboard's ``detect_port``.

    Raises:
        RuntimeError: If detection is requested but no laser is found.
    """
    if not (RUN_ON_HARDWARE and config.get("detect_laser_port")):
        return

    # hardware-only device lib; not importable in sim
    from flowgames.vision.hw.laser import Laser  # noqa: PLC0415

    detected = Laser.detect_port()
    if not detected:
        raise RuntimeError(
            "detect_laser_port is set but no laser was detected."
        )
    config["laser_port"] = detected[0]


def launch_camera(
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
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    from flowgames.vision.publisher import ImagePublisher  # noqa: PLC0415

    _resolve_laser_port(config)

    name = config["name"]
    info_topic = config["info_topic"]
    run_start_time = config.get("run_start_time")

    global summary_logger, episodic_logger
    _summary_logger, _episodic_logger = create_component_loggers(
        name=name,
        first_episode_number=config["first_episode_number"],
        run_start_time=run_start_time,
    )
    set_loggers(_summary_logger, _episodic_logger)
    summary_logger, episodic_logger = get_loggers()
    assert (
        summary_logger is not None
    ), "summary_logger is None in camera_launcher"
    assert (
        episodic_logger is not None
    ), "episodic_logger is None in camera_launcher"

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
    seeding_density_topic: str = config.get("seeding_density_topic", "")
    (
        publish_enabled,
        log_enabled,
        log_full_s,
        stream_active,
    ) = resolve_stream_controls(config)

    pub_images = stream_active["image"]
    pub_flow = stream_active["flow"]
    pub_seeding_density = stream_active["seeding_density"]
    flow_input_width_cfg = config.get("flow_input_width")
    flow_input_height_cfg = config.get("flow_input_height")
    seeding_input_width_cfg = config.get("seeding_input_width")
    seeding_input_height_cfg = config.get("seeding_input_height")
    camera_config = config.get("camera_config", {})
    camera_width_cfg = camera_config.get("image_width")
    camera_height_cfg = camera_config.get("image_height")
    flow_input_width = int(
        flow_input_width_cfg
        if flow_input_width_cfg is not None
        else camera_width_cfg
    )
    flow_input_height = int(
        flow_input_height_cfg
        if flow_input_height_cfg is not None
        else camera_height_cfg
    )
    seeding_input_width = int(
        seeding_input_width_cfg
        if seeding_input_width_cfg is not None
        else camera_width_cfg
    )
    seeding_input_height = int(
        seeding_input_height_cfg
        if seeding_input_height_cfg is not None
        else camera_height_cfg
    )
    summary_logger.info(
        f"Camera launcher for node '{name}' configuration: "
        f"publish={publish_enabled}, log={log_enabled}, "
        f"log_full_s={log_full_s}, image/flow stats logging=min/mean/max."
    )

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

    # Log and start the publishing loop
    summary_logger.info("Starting ImagePublisher node.")

    # Sampling schedule keys expected in config.
    # Example:
    #   config["sampling_hz"] = {"image": 30.0, "flow": 15.0, "seeding_density": 1.0}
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
        next_sample = start_time
        while next_sample < now0:
            next_sample += period
        next_publish[key] = next_sample
        publish_counters[key] = 0
        last_publish[key] = now0

    for stream in ("image", "flow"):
        interval_s = log_full_s.get(stream)
        if interval_s is not None:
            full_log_periods[stream] = float(interval_s)
            next_full_log[stream] = now0 + float(interval_s)

    # Get one valid image pair before sending "ready" signal.
    last_log_time = -float("inf")
    while True:
        now = time.perf_counter()
        # Log one message every second
        if now - last_log_time >= 1:
            summary_logger.info(
                "Waiting for valid image pair before sending ready signal..."
            )
            last_log_time = now
        image1, image2 = image_publisher.get_images()
        if image1 is not None and image2 is not None:
            break
        time.sleep(POLLING_TIME_S)
    summary_logger.info(
        "Successfully got initial valid image pair, sending ready signal."
    )

    info_msg = FlowGamesInfo(
        node_id=name,
        state="ready",
    )
    image_publisher.publish(info_topic, info_msg.to_dict())
    # Poll interval while waiting for the next fresh pair: a fraction of the
    # fastest stream period -- short enough to catch frames promptly, but long
    # enough to yield the CPU/GIL to the grab worker.
    gate_sleep_s = min(periods.values()) / 10.0
    last_pub_seq = -1

    # Freeze + disable GC; the per-frame churn is cycle-free, so no collect.
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        with gg.GracefulShutdown() as g:
            while not image_publisher.stopping and not g.stop:
                now = time.perf_counter()
                due_topics = [
                    t for t, t_next in next_publish.items() if now >= t_next
                ]

                # Sensor-paced: act only when a topic is due AND a FRESH pair
                # has arrived from the self-paced grab worker. Re-publishing the
                # same buffered pair when the wall-clock schedule catches up
                # after a stall would burst well above the camera rate. Keep the
                # sleep so the loop never busy-spins (which floods the ports).
                seq = image_publisher.latest_seq()
                if len(due_topics) == 0 or seq == last_pub_seq:
                    time.sleep(gate_sleep_s)
                    continue
                last_pub_seq = seq

                image1, image2 = image_publisher.get_images()
                if image1 is None or image2 is None:
                    summary_logger.debug(
                        "Failed to get images from camera."
                    )
                    time.sleep(POLLING_TIME_S)
                    continue

                if "image" in due_topics:
                    assert (
                        image1 is not None
                    ), "image1 is None when trying to publish images"
                    assert (
                        image2 is not None
                    ), "image2 is None when trying to publish images"
                    image_pair = np.stack([image1, image2], axis=-1)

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
                            prefix=f"timing/{name}/dt_img_pub_s",
                            logger_type="episodic",
                        )
                        publish_counters["image"] += 1
                        last_publish["image"] = time_after_publish

                    if log_enabled["image"]:
                        log_array_stats(
                            array=image_pair,
                            prefix=f"{name}/image",
                            timing_prefix=f"timing/{name}/images_stats_compute_time_s",
                            channel_names=("1", "2"),
                        )
                    if (
                        "image" in next_full_log
                        and now >= next_full_log["image"]
                    ):
                        log_value(
                            value=image_pair[..., 0],
                            prefix=f"{name}/image1",
                            logger_type="episodic",
                        )
                        log_value(
                            value=image_pair[..., 1],
                            prefix=f"{name}/image2",
                            logger_type="episodic",
                        )
                        next_full_log["image"] += full_log_periods["image"]

                    # Clamp to now so a stall drops missed slots instead of
                    # replaying a burst on the next fresh frames. No-op when
                    # on schedule; only the bus-publish cadence is affected
                    # (acquisition runs in the grab worker, decoupled).
                    next_publish["image"] = max(
                        next_publish["image"] + periods["image"], now
                    )

                if "flow" in due_topics or "seeding_density" in due_topics:
                    assert (
                        image1 is not None
                    ), "image1 is None when trying to compute flow or seeding density"
                    assert (
                        image2 is not None
                    ), "image2 is None when trying to compute flow or seeding density"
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

                    if log_enabled["flow"]:
                        log_array_stats(
                            array=flow,
                            prefix=f"{name}/flow",
                            timing_prefix=f"timing/{name}/flow_stats_compute_time_s",
                            channel_names=("x", "y"),
                        )
                    if "flow" in next_full_log and now >= next_full_log["flow"]:
                        log_value(
                            value=flow,
                            prefix=f"{name}/flow",
                            logger_type="episodic",
                        )
                        next_full_log["flow"] += full_log_periods["flow"]
                    if publish_enabled["flow"]:
                        start_publish_flow = time.perf_counter()
                        image_publisher.publish_flow(
                            topic=flow_topic,
                            flow=flow,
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
                            prefix=f"timing/{name}/dt_flow_pub_s",
                            logger_type="episodic",
                        )
                        publish_counters["flow"] += 1
                        last_publish["flow"] = time_after_publish
                    next_publish["flow"] = max(
                        next_publish["flow"] + periods["flow"], now
                    )

                if "seeding_density" in due_topics:
                    summary_logger.debug(
                        "Computing and publishing seeding density."
                    )
                    assert (
                        seeding_image1_jax is not None
                    ), "seeding_image1_jax is None when trying to compute seeding density"
                    assert (
                        seeding_image2_jax is not None
                    ), "seeding_image2_jax is None when trying to compute seeding density"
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
                            prefix=f"timing/{name}/dt_seed_pub_s",
                            logger_type="episodic",
                        )
                        publish_counters["seeding_density"] += 1
                        last_publish["seeding_density"] = time_after_publish
                    next_publish["seeding_density"] = max(
                        next_publish["seeding_density"]
                        + periods["seeding_density"],
                        now,
                    )

    except Exception as e:
        assert (
            summary_logger is not None
        ), "summary_logger is None in camera_launcher exception handler"
        summary_logger.error(f"Exception in camera launcher: {e}")
        info_msg = FlowGamesInfo(
            node_id=name,
            state="fatal",
            error_message=str(e),
        )
        for future in image_publisher.publish(info_topic, info_msg.to_dict()):
            future.result()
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
                f"Error while stopping camera node '{image_publisher.name}': error:{e}"
            )
        info_msg = FlowGamesInfo(
            node_id=name,
            state="terminated",
        )
        for future in image_publisher.publish(info_topic, info_msg.to_dict()):
            future.result()
        for key, count in publish_counters.items():
            if not publish_enabled.get(key, False):
                continue
            log_value(
                count,
                f"{name}/total_{key}_published",
                logger_type="summary",
            )
        summary_logger.info("Camera node has been stopped.")
        gg.finish()

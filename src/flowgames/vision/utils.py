"""Utility functions for the vision module."""

import time
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.logging import log_value
from flowgames.utils import EPS
from flowgames.validation import is_number
from flowgames.vision.flow_diagnostics import validate_flow_diagnostics

# The file formats full images can be logged in.
LOG_FULL_FORMATS = ("png", "jpg", "jpeg")

REQUIRED_CONFIG_KEYS: list[str] = [
    "name",
    "command_topic",
    "info_topic",
    "sampling_hz",
    "camera_config",
]

STREAM_KEYS = ("image", "flow", "seeding_density")


def resolve_stream_controls(
    config: dict,
) -> tuple[
    dict[str, bool],
    dict[str, bool],
    dict[str, float | None],
    dict[str, bool],
]:
    """Resolve publish/log controls for camera streams."""
    image_topic = config.get("image_topic") or None
    flow_topic = config.get("flow_topic") or None
    seeding_density_topic = config.get("seeding_density_topic") or None
    publish_cfg = config.get("publish", {})
    log_cfg = config.get("log", {})
    log_full_cfg = config.get("log_full_s", {})

    # Determine which topics are configured based on the presence of topic names
    # in the config
    topics_configured = {
        "image": image_topic is not None,
        "flow": flow_topic is not None,
        "seeding_density": seeding_density_topic is not None,
    }

    # If a topic is configured by default publish/log is enabled for that topic
    publish_enabled = {
        "image": bool(publish_cfg.get("image", topics_configured["image"])),
        "flow": bool(publish_cfg.get("flow", topics_configured["flow"])),
        "seeding_density": bool(
            publish_cfg.get(
                "seeding_density", topics_configured["seeding_density"]
            )
        ),
    }

    # If a topic is published by default logging is also enabled for that topic
    log_enabled = {
        "image": bool(log_cfg.get("image", publish_enabled["image"])),
        "flow": bool(log_cfg.get("flow", publish_enabled["flow"])),
        "seeding_density": bool(
            log_cfg.get("seeding_density", publish_enabled["seeding_density"])
        ),
    }
    log_full_s = {
        "image": (
            float(log_full_cfg["image"])
            if log_full_cfg.get("image", None) is not None
            else None
        ),
        "flow": (
            float(log_full_cfg["flow"])
            if log_full_cfg.get("flow", None) is not None
            else None
        ),
    }
    # One full image an episode (log_full_at_s) also needs the image stream.
    log_full_at_image = config.get("log_full_at_s", {}).get("image")
    stream_active = {
        "image": (
            publish_enabled["image"]
            or log_enabled["image"]
            or log_full_s["image"] is not None
            or log_full_at_image is not None
        ),
        "flow": (
            publish_enabled["flow"]
            or log_enabled["flow"]
            or log_full_s["flow"] is not None
        ),
        "seeding_density": (
            publish_enabled["seeding_density"] or log_enabled["seeding_density"]
        ),
    }
    return publish_enabled, log_enabled, log_full_s, stream_active


def log_array_stats(
    *,
    array: np.ndarray,
    prefix: str,
    timing_prefix: str,
    channel_names: tuple[str, ...] | None = None,
) -> None:
    """Log min/mean/max stats for 2D/3D arrays and the stats computation time.

    Supported shapes:
    - (H, W)
    - (H, W, C) with C in {1, 2}

    Args:
        array: The input array to log stats for.
        prefix:
            The prefix for the stat names
            (e.g. "flow" -> logs "flow_mean", "flow_min", "flow_max").
        timing_prefix:
            The prefix for the timing stat name
            (e.g. "flow_stats_time" -> logs "flow_stats_time").
        channel_names:
            Optional tuple of channel names to use for 3D arrays.
            If provided, its length must match ``C``.
            If None and C=2, defaults to ("c0", "c1").

    Raises:
        ValueError: If the input array has an unsupported shape.
        ValueError: If ``channel_names`` is provided and its length is different
            from ``C``.
    """
    start_stats = time.perf_counter()

    if array.ndim == 2:
        _log_min_mean_max(array=array, prefix=prefix)
    elif array.ndim == 3:
        channels = array.shape[-1]
        if channels not in (1, 2):
            raise ValueError(
                "Stats logging supports only C=1 or C=2 for 3D arrays, got"
                f" C={channels}."
            )
        if channel_names is not None and len(channel_names) != channels:
            raise ValueError(
                f"channel_names must contain exactly {channels} names for"
                f" C={channels} arrays."
            )
        if channels == 1:
            array2d = array[..., 0]
            _log_min_mean_max(array=array2d, prefix=prefix)
        else:
            names = channel_names if channel_names is not None else ("c0", "c1")
            for channel_idx, channel_name in enumerate(names):
                ch = array[..., channel_idx]
                _log_min_mean_max(
                    array=ch,
                    prefix=f"{prefix}_{channel_name}",
                )
    else:
        raise ValueError(
            "Stats logging supports only 2D/3D arrays, got shape"
            f" {array.shape}."
        )

    log_value(
        value=float(time.perf_counter() - start_stats),
        prefix=timing_prefix,
        logger_type="episodic",
    )


def _log_min_mean_max(*, array: np.ndarray, prefix: str) -> None:
    """Log min/mean/max for a single 2D numeric array."""
    log_value(
        value=float(np.mean(array)),
        prefix=f"{prefix}_mean",
        logger_type="episodic",
    )
    log_value(
        value=float(np.min(array)),
        prefix=f"{prefix}_min",
        logger_type="episodic",
    )
    log_value(
        value=float(np.max(array)),
        prefix=f"{prefix}_max",
        logger_type="episodic",
    )


def round_up_to_multiple(number: int, multiple: int) -> int:
    """Round up a number to the nearest multiple.

    Args:
        number: The number to round up.
        multiple: The multiple to round up to.

    Returns:
        int: The rounded up number.
    """
    if number % multiple == 0:
        return number
    return (number + multiple - 1) // multiple * multiple


def is_int(val: int | float) -> bool:
    """Check if a value is an integer.

    Args:
        val: The value to check.

    Returns:
        bool: True if the value is an integer, False otherwise.
    """
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        if abs(val - int(val)) < EPS:
            return True
    return False


def rectify_image(
    image: np.ndarray, H: np.ndarray, output_size: tuple
) -> np.ndarray:
    """Applies perspective transformation to rectify the image.

    Args:
        image: The image to rectify.
        H: The homography matrix.
        output_size: The size of the output image.

    Returns:
        np.ndarray: The rectified image.
    """
    return cv2.warpPerspective(image, H, output_size)


def ensure_shape(
    image: np.ndarray,
    *,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Wrapper around ``cv2.resize`` with a no-op fast path.

    Args:
        image: Input image as numpy array.
        target_height: Desired output height.
        target_width: Desired output width.

    Returns:
        The original image when already at target shape, otherwise a resized
        copy.
    """
    if image.shape[0] == target_height and image.shape[1] == target_width:
        return image

    return cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )


# Validation follows the public config order and retains cross-field values so
# each failure can name the exact invalid setting instead of generic subchecks.
def _check_config_shape(
    config: dict, network_config: TinyNetworkConfig
) -> None:
    """Check the argument types and that every required key is present.

    Args:
        config: User config dict (camera, laser, topics, etc).
        network_config: TinyROS network config.

    Raises:
        ValueError: If either argument has the wrong type, or a required
            config key is absent.
    """
    if not isinstance(config, dict):
        raise ValueError("config must be a dict[str, Any].")

    if not isinstance(network_config, TinyNetworkConfig):
        raise ValueError("network_config must be a TinyNetworkConfig instance.")

    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"config is missing required keys: {missing}")


def _check_node_topics(
    config: dict, network_config: TinyNetworkConfig
) -> Mapping[str, Any]:
    """Check the node and its command/info topics against the network.

    Args:
        config: User config dict (camera, laser, topics, etc).
        network_config: TinyROS network config.

    Returns:
        The topics this node publishes, keyed by topic name.

    Raises:
        ValueError: If the node is unknown, or a topic is not wired for it.
    """
    name = config["name"]
    if name not in network_config.nodes:
        raise ValueError(f"'name' '{name}' not found in network_config nodes.")

    subs = network_config.get_subscribers_for_node(name)
    pubs = network_config.get_publishers_for_node(name)

    command_topic = config["command_topic"]
    info_topic = config["info_topic"]
    if command_topic not in subs:
        raise ValueError(
            f"'command_topic' '{command_topic}' not found in network_config"
            f" subscribers for node '{name}'."
        )
    if info_topic not in pubs:
        raise ValueError(
            f"'info_topic' '{info_topic}' not found in network_config"
            f" publishers for node '{name}'."
        )
    return pubs


def _check_scalar_settings(config: dict) -> None:
    """Check the launcher's scalar settings.

    Args:
        config: User config dict (camera, laser, topics, etc).

    Raises:
        ValueError: If a seed, timeout, warm-up count or rate table is not
            of the required type or range.
    """
    seed = config.get("seed", 0)
    if not isinstance(seed, int):
        raise ValueError("'seed' must be an integer.")

    first_image_pair_timeout_s = config.get("first_image_pair_timeout_s", 60.0)
    if (
        not is_number(first_image_pair_timeout_s)
        or float(first_image_pair_timeout_s) <= 0.0
    ):
        raise ValueError(
            "'first_image_pair_timeout_s' must be a positive finite number "
            "of seconds."
        )
    if not isinstance(config.get("first_image_optional", False), bool):
        raise ValueError("'first_image_optional' must be a boolean.")

    warmup_iters = config.get("warmup_iters", 5)
    if not isinstance(warmup_iters, int) or warmup_iters <= 0:
        raise ValueError("'warmup_iters' must be a positive integer.")

    sampling_hz = config["sampling_hz"]
    if not isinstance(sampling_hz, dict) or len(sampling_hz) == 0:
        raise ValueError(
            "'sampling_hz' must be specified in the config as a non-empty"
            " dictionary."
        )


def _check_stream_keys(table: dict, label: str) -> None:
    """Check that every key of a toggle table names a known stream.

    Args:
        table: The 'publish' or 'log' table to check.
        label: The table's config key, used in the error message.

    Raises:
        ValueError: If a key does not name one of STREAM_KEYS.
    """
    for key in table:
        if key not in STREAM_KEYS:
            raise ValueError(
                f"Invalid key '{key}' in '{label}'. Must be one of"
                f" {STREAM_KEYS}."
            )


def _check_boolean_toggles(table: dict, label: str) -> None:
    """Check that every value of a toggle table is a boolean.

    Args:
        table: The 'publish' or 'log' table to check.
        label: The table's config key, used in the error message.

    Raises:
        ValueError: If a value is not a boolean.
    """
    for key, value in table.items():
        if not isinstance(value, bool):
            raise ValueError(f"'{label}.{key}' must be a boolean.")


def _check_stream_toggles(config: dict) -> None:
    """Check the 'publish'/'log'/'log_full_s' tables and 'log_full_wandb'.

    Args:
        config: User config dict (camera, laser, topics, etc).

    Raises:
        ValueError: If a table is not a dict, names a stream that does not
            exist, or carries a value of the wrong type.
    """
    publish_cfg = config.get("publish", {})
    log_cfg = config.get("log", {})
    log_full_cfg = config.get("log_full_s", {})

    if not isinstance(publish_cfg, dict):
        raise ValueError("'publish' must be a dict when specified.")
    if not isinstance(log_cfg, dict):
        raise ValueError("'log' must be a dict when specified.")
    if not isinstance(log_full_cfg, dict):
        raise ValueError("'log_full_s' must be a dict when specified.")

    # Keys are checked across every table before any value is, so a
    # misspelled stream is reported ahead of a mistyped toggle.
    _check_stream_keys(publish_cfg, "publish")
    _check_stream_keys(log_cfg, "log")
    for key in log_full_cfg:
        if key not in ("image", "flow"):
            raise ValueError(
                "Invalid key in 'log_full_s'. Allowed keys are 'image' and"
                " 'flow'."
            )

    _check_boolean_toggles(publish_cfg, "publish")
    _check_boolean_toggles(log_cfg, "log")
    for key, value in log_full_cfg.items():
        if value is not None and (
            not isinstance(value, (int, float)) or value <= 0
        ):
            raise ValueError(
                f"'log_full_s.{key}' must be null or a positive number"
                " (seconds)."
            )
    if not isinstance(config.get("log_full_wandb", True), bool):
        raise ValueError("'log_full_wandb' must be a boolean.")
    _check_log_full_at_s(config.get("log_full_at_s", {}))
    if config.get("log_full_format", "png") not in LOG_FULL_FORMATS:
        raise ValueError(
            f"'log_full_format' must be one of {', '.join(LOG_FULL_FORMATS)},"
            f" got {config.get('log_full_format')!r}."
        )


def _check_log_full_at_s(log_full_at: object) -> None:
    """Check the time into each episode its full image is logged at.

    Args:
        log_full_at: The config's ``log_full_at_s`` table.

    Raises:
        ValueError: If it is not a dict, names a stream other than
            ``image``, or holds anything but null or a time of 0 or more.
    """
    if not isinstance(log_full_at, dict):
        raise ValueError("'log_full_at_s' must be a dict when specified.")
    for key, value in log_full_at.items():
        if key != "image":
            raise ValueError(
                f"Invalid key {key!r} in 'log_full_at_s'. The allowed key is"
                " 'image'."
            )
        if value is not None and (not is_number(value) or value < 0):
            raise ValueError(
                f"'log_full_at_s.{key}' must be null or a time of 0 or more"
                f" (seconds into each episode), got {value!r}."
            )


def _check_stream_topics(
    config: dict, pubs: Mapping[str, Any]
) -> dict[str, bool]:
    """Check that every enabled stream names a topic this node publishes.

    Args:
        config: User config dict (camera, laser, topics, etc).
        pubs: The topics this node publishes, keyed by topic name.

    Returns:
        Which streams are active, keyed by stream name.

    Raises:
        ValueError: If a topic has the wrong type, no stream is active, a
            published stream names no topic, or a topic is not wired for
            this node.
    """
    name = config["name"]
    image_topic = config.get("image_topic", None)
    flow_topic = config.get("flow_topic", None)
    seeding_density_topic = config.get("seeding_density_topic", None)

    if not isinstance(image_topic, (str, type(None))):
        raise ValueError("'image_topic' must be a string or None.")
    if not isinstance(flow_topic, (str, type(None))):
        raise ValueError("'flow_topic' must be a string or None.")
    if not isinstance(seeding_density_topic, (str, type(None))):
        raise ValueError("'seeding_density_topic' must be a string or None.")

    # An empty topic name configures no topic at all.
    image_topic = image_topic if image_topic else None
    flow_topic = flow_topic if flow_topic else None
    seeding_density_topic = (
        seeding_density_topic if seeding_density_topic else None
    )

    publish_enabled, _, _, stream_active = resolve_stream_controls(config)

    if not any(stream_active.values()):
        raise ValueError(
            "No active camera streams. Enable at least one stream in 'publish',"
            " 'log', or 'log_full_s'."
        )

    if publish_enabled["image"] and image_topic is None:
        raise ValueError(
            "Image publishing is enabled but 'image_topic' is missing."
        )
    if publish_enabled["flow"] and flow_topic is None:
        raise ValueError(
            "Flow publishing is enabled but 'flow_topic' is missing."
        )
    if publish_enabled["seeding_density"] and seeding_density_topic is None:
        raise ValueError(
            "Seeding density publishing is enabled but 'seeding_density_topic'"
            " is missing."
        )

    if image_topic is not None and image_topic not in pubs:
        raise ValueError(
            f"'image_topic' '{image_topic}' not found in network_config"
            f" publishers for node '{name}'."
        )
    if flow_topic is not None and flow_topic not in pubs:
        raise ValueError(
            f"'flow_topic' '{flow_topic}' not found in network_config"
            f" publishers for node '{name}'."
        )
    if seeding_density_topic is not None and seeding_density_topic not in pubs:
        raise ValueError(
            f"'seeding_density_topic' '{seeding_density_topic}' not found in"
            f" network_config publishers for node '{name}'."
        )
    validate_flow_diagnostics(
        config.get("flow_diagnostics", {}),
        flow_published=publish_enabled["flow"],
        topics=pubs,
    )
    _check_reference_flow(config, pubs, stream_active["flow"])
    return stream_active


def _check_reference_flow(
    config: dict, pubs: Mapping[str, Any], flow_active: bool
) -> None:
    """Require a distinct, wired topic for episode-stamped primary flow."""
    reference = config.get("reference_flow")
    if reference is not None:
        if not isinstance(reference, dict) or not flow_active:
            raise ValueError(
                "reference_flow requires a mapping and an active flow stream."
            )
        if reference.get("topic") not in pubs:
            raise ValueError(
                "reference_flow.topic must be wired in the network."
            )
        if reference["topic"] in tuple(
            config.get(key)
            for key in ("flow_topic", "image_topic", "seeding_density_topic")
        ):
            raise ValueError("reference_flow.topic must be a separate topic.")


def _check_sampling_rates(config: dict, stream_active: dict[str, bool]) -> None:
    """Check that every rate is positive and every active stream has one.

    Args:
        config: User config dict (camera, laser, topics, etc).
        stream_active: Which streams are active, keyed by stream name.

    Raises:
        ValueError: If a rate is not positive, names an unknown stream, or
            an active stream has no rate.
    """
    sampling_hz = config["sampling_hz"]
    for topic, hz in sampling_hz.items():
        if not isinstance(hz, (int, float)) or hz <= 0:
            raise ValueError(
                f"Invalid sampling rate for topic '{topic}': {hz}. Must be a"
                " positive number."
            )
        if topic not in ["image", "flow", "seeding_density"]:
            raise ValueError(
                f"Invalid topic '{topic}' in 'sampling_hz'. Must be 'image',"
                " 'flow', or 'seeding_density'."
            )

    for stream in STREAM_KEYS:
        if stream_active[stream] and stream not in sampling_hz:
            raise ValueError(
                f"Stream '{stream}' is active but no rate is provided in"
                " 'sampling_hz'."
            )


def _check_frames_per_grab(
    config: dict, stream_active: dict[str, bool]
) -> None:
    """Check that a grab is a pair, or one frame where pairs are not needed.

    Args:
        config: User config dict (camera, laser, topics, etc).
        stream_active: Which streams are active, keyed by stream name.

    Raises:
        ValueError: If ``frames_per_grab`` is neither 1 nor 2, or is 1 with
            flow or seeding density active or the image stream published:
            those work on image pairs.
    """
    frames_per_grab = config.get("frames_per_grab", 2)
    if (
        not isinstance(frames_per_grab, int)
        or isinstance(frames_per_grab, bool)
        or frames_per_grab not in (1, 2)
    ):
        raise ValueError(
            "'frames_per_grab' must be 1 or 2 (one frame or an image pair a "
            f"grab), got {frames_per_grab!r}."
        )
    if frames_per_grab == 2:
        return
    for stream in ("flow", "seeding_density"):
        if stream_active[stream]:
            raise ValueError(
                f"'frames_per_grab' is 1, but {stream} streams need image "
                "pairs."
            )
    publish_enabled, _, _, _ = resolve_stream_controls(config)
    if publish_enabled["image"]:
        raise ValueError(
            "'frames_per_grab' is 1, but the image topic carries pairs: log "
            "the frames ('log', 'log_full_s') instead of publishing them."
        )


def _check_flow_settings(config: dict, stream_active: dict[str, bool]) -> None:
    """Check the flow estimator settings when the flow stream is active.

    Args:
        config: User config dict (camera, laser, topics, etc).
        stream_active: Which streams are active, keyed by stream name.

    Raises:
        ValueError: If the estimator config or an output/input shape is
            missing or not a positive integer.
    """
    if not stream_active["flow"]:
        return

    ff_estimator_config = config.get("ff_estimator_config", None)
    if ff_estimator_config is None or not isinstance(
        ff_estimator_config, (dict, str)
    ):
        raise ValueError(
            "'ff_estimator_config' must be specified as a dictionary or"
            " string when 'flow_topic' is provided."
        )

    flow_width = config.get("flow_width", None)
    flow_height = config.get("flow_height", None)
    if (flow_width is None) != (flow_height is None):
        raise ValueError(
            "'flow_width' and 'flow_height' must be both specified or both"
            " omitted."
        )
    if flow_width is not None and (
        not isinstance(flow_width, int) or flow_width <= 0
    ):
        raise ValueError("'flow_width' must be a positive integer.")
    if flow_height is not None and (
        not isinstance(flow_height, int) or flow_height <= 0
    ):
        raise ValueError("'flow_height' must be a positive integer.")

    flow_input_width = config.get("flow_input_width", None)
    flow_input_height = config.get("flow_input_height", None)
    if (flow_input_width is None) != (flow_input_height is None):
        raise ValueError(
            "'flow_input_width' and 'flow_input_height' must be both"
            " specified or both omitted."
        )
    if flow_input_width is not None and (
        not isinstance(flow_input_width, int) or flow_input_width <= 0
    ):
        raise ValueError("'flow_input_width' must be a positive integer.")
    if flow_input_height is not None and (
        not isinstance(flow_input_height, int) or flow_input_height <= 0
    ):
        raise ValueError("'flow_input_height' must be a positive integer.")


def _check_seeding_settings(
    config: dict, stream_active: dict[str, bool]
) -> None:
    """Check the seeding estimator settings when that stream is active.

    Args:
        config: User config dict (camera, laser, topics, etc).
        stream_active: Which streams are active, keyed by stream name.

    Raises:
        ValueError: If the estimator config or an input shape is missing or
            not a positive integer.
    """
    if not stream_active["seeding_density"]:
        return

    seeding_estimator_config = config.get("seeding_estimator_config", None)
    if seeding_estimator_config is None or not isinstance(
        seeding_estimator_config, (dict, str)
    ):
        raise ValueError(
            "'seeding_estimator_config' must be specified as a dictionary"
            " or string when 'seeding_density_topic' is provided."
        )

    seeding_input_width = config.get("seeding_input_width", None)
    seeding_input_height = config.get("seeding_input_height", None)
    if (seeding_input_width is None) != (seeding_input_height is None):
        raise ValueError(
            "'seeding_input_width' and 'seeding_input_height' must be both"
            " specified or both omitted."
        )
    if seeding_input_width is not None and (
        not isinstance(seeding_input_width, int) or seeding_input_width <= 0
    ):
        raise ValueError("'seeding_input_width' must be a positive integer.")
    if seeding_input_height is not None and (
        not isinstance(seeding_input_height, int) or seeding_input_height <= 0
    ):
        raise ValueError("'seeding_input_height' must be a positive integer.")


def _check_image_settings(config: dict, stream_active: dict[str, bool]) -> None:
    """Check the published image size when the image stream is active.

    Args:
        config: User config dict (camera, laser, topics, etc).
        stream_active: Which streams are active, keyed by stream name.

    Raises:
        ValueError: If a dimension is missing or not a positive integer.
    """
    if not stream_active["image"]:
        return

    image_width = config.get("image_width", None)
    image_height = config.get("image_height", None)
    if image_width is not None and (
        not isinstance(image_width, int) or image_width <= 0
    ):
        raise ValueError("'image_width' must be a positive integer.")
    if image_height is not None and (
        not isinstance(image_height, int) or image_height <= 0
    ):
        raise ValueError("'image_height' must be a positive integer.")


def _check_jax_settings(config: dict) -> None:
    """Check the JAX device and allocation settings.

    Args:
        config: User config dict (camera, laser, topics, etc).

    Raises:
        ValueError: If the preallocation flag, its fraction or the device
            number is not of the required type or range.
    """
    preallocate = config.get("preallocate", True)
    preallocate_fraction = config.get("preallocate_fraction", None)
    gpu = config.get("gpu", 0)

    if not isinstance(preallocate, bool):
        raise ValueError("'preallocate' must be a boolean (True or False).")
    if preallocate_fraction is not None:
        if not isinstance(preallocate_fraction, (int, float)):
            raise ValueError(
                "'preallocate_fraction' must be a number between 0.0 and 1.0."
            )
        if not (0.0 <= preallocate_fraction <= 1.0):
            raise ValueError(
                "'preallocate_fraction' must be between 0.0 and 1.0."
            )
    if not isinstance(gpu, int):
        raise ValueError("'gpu' must be an integer.")
    if gpu < -1:
        raise ValueError(
            "'gpu' must be -1 (CPU) or a non-negative GPU device number."
        )


def input_checks(config: dict, network_config: TinyNetworkConfig) -> None:
    """Perform input checks for camera launcher.

    The checks run in the order the launcher depends on: the config shape
    first, then the node's wiring, then each stream's settings. The first
    failure is reported, so the order decides which message a broken config
    produces.

    Args:
        config: User config dict (camera, laser, topics, etc).
        network_config: TinyROS network config.

    Raises:
        ValueError: If any setting is missing, of the wrong type, or not
            wired for this node in the network config.
    """
    _check_config_shape(config, network_config)
    pubs = _check_node_topics(config, network_config)
    _check_scalar_settings(config)
    _check_stream_toggles(config)
    stream_active = _check_stream_topics(config, pubs)
    _check_frames_per_grab(config, stream_active)
    _check_sampling_rates(config, stream_active)
    _check_flow_settings(config, stream_active)
    _check_seeding_settings(config, stream_active)
    _check_image_settings(config, stream_active)

    if not isinstance(config["camera_config"], dict):
        raise ValueError("'camera_config' must be a dictionary.")

    _check_jax_settings(config)

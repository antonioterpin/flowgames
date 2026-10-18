"""Shared conventions for the hardware diagnostic commands.

Every hardware/sim diagnostic repeats the same scaffolding: load its YAML
config with the machine-local overlay layered on top, detect a device or
die, pace a command loop without busy-spinning, parse per-motor CLI specs,
summarize a delay series, and attach W&B. This module is the single copy of
that scaffolding; the scripts import from here instead of drifting apart.
(Console attachment is not here: that single site is
``flowgames.logging.attach_console``, shared by the whole repo.)

Importing this module has no side effects (no goggles attach, no W&B run,
no device I/O) -- everything happens in the functions the scripts call from
their ``main()``.
"""

from __future__ import annotations

import argparse
import datetime
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

import goggles as gg
import numpy as np

from flowgames.local_config import (
    deep_merge,
    local_config_path,
    prune_nulls,
)
from flowgames.settings import WANDB_PROJECT

logger = gg.get_logger(
    "flowgames.hw_diagnostics",
    scope="flowgames.hw_diagnostics",
)

# One pacing sleep for every polling loop in the diagnostics family.
# 1e-4 s: Linux wakeup granularity is ~50-100 us, so a shorter sleep only
# multiplies syscalls without improving timing, while 100 us of pacing
# slack is negligible against the 30 Hz control periods these loops run at.
PACING_SLEEP_S = 1e-4

# Where full measurement series are persisted (see ``log_series``).
SERIES_DIR = Path("results/hw_diagnostics")


def attach_wandb(
    experiment: str, params: dict[str, Any], *, enabled: bool
) -> None:
    """Attach the W&B handler for a diagnostic run (no-op when disabled).

    The project comes from ``flowgames.settings.WANDB_PROJECT`` so the
    ``FLOWGAMES_WANDB_PROJECT`` override works for every diagnostic; a
    timestamped ``run`` key is added automatically.

    Args:
        experiment: Experiment name recorded in the run config.
        params: Run parameters; values are stringified for the W&B config.
        enabled: Attach only when True (wire to ``--no-wandb``).
    """
    if not enabled:
        return
    gg.attach(
        gg.WandBHandler(
            project=WANDB_PROJECT,
            config={
                "experiment": experiment,
                **{key: str(value) for key, value in params.items()},
                "run": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
            },
        ),
        scopes=["flowgames"],
    )


def default_config_path(script_file: str, *parts: str) -> str:
    """Resolve a config path relative to the calling script's own file.

    Diagnostics are run from arbitrary working directories (ops people do
    not always run from the repo root), so default config locations must be
    anchored to the script's file, never the CWD.

    Args:
        script_file: The calling script's ``__file__``.
        *parts: Path components from the script's directory to the config.

    Returns:
        The normalized absolute path to the config file.
    """
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(script_file)), *parts)
    )


class LocalConfigError(RuntimeError):
    """A machine-local config value is needed but not set on this machine."""


# Local overlay: one git-ignored file per install holding the values that
# identify the tabletop water channel and the machine driving it (device
# serials, calibration results, vendor install paths). The committed configs
# carry ``null`` sentinels for these keys.
_CONFIGS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "configs"
)
LOCAL_CONFIG_PATH = local_config_path()


def local_values_error(dotted_keys: Sequence[str]) -> LocalConfigError:
    """Build the error for machine-local keys not set on this machine.

    Args:
        dotted_keys: Fully qualified keys, config name first
            (e.g. ``'vision.camera_config.laser_port'``).

    Returns:
        The error to raise; its message names every key and points at the
        overlay example file and the setup walkthrough.
    """
    quoted = ", ".join(f"'{key}'" for key in dotted_keys)
    plural = len(dotted_keys) > 1
    return LocalConfigError(
        f"Local value{'s' if plural else ''} {quoted} for this tabletop "
        f"water channel {'are' if plural else 'is'} not set. Copy "
        "local.yaml.example (repository root) to local.yaml and fill it "
        "in -- see docs/hw_diagnostics/local-config.md."
    )


def require_local_values(
    config: dict[str, Any], name: str, keys: Sequence[str]
) -> None:
    """Raise unless every dotted key resolves to a value in ``config``.

    Args:
        config: The layered config to check.
        name: The config's logical name; prefixes the keys in the error.
        keys: Dotted key paths relative to the config root, e.g.
            ``'camera_config.laser_port'``.

    Raises:
        LocalConfigError: Naming every key that is missing or None.
    """
    missing = []
    for dotted in keys:
        node: Any = config
        for part in dotted.split("."):
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if node is None:
            missing.append(f"{name}.{dotted}")
    if missing:
        raise local_values_error(missing)


def load_local_config(
    name: str,
    *,
    path: str | None = None,
    require: Sequence[str] = (),
) -> gg.PrettyConfig:
    """Load a diagnostics config with the machine-local overlay on top.

    The values identifying the tabletop water channel and the machine
    driving it -- device serials, calibration results, vendor install
    paths -- live in the git-ignored per-install overlay ``local.yaml`` at
    the repository root. The overlay's top-level
    ``name`` section is deep-merged over the base file: nested dicts merge
    key by key, scalars and lists are replaced whole. After the merge, keys
    whose value is still ``null`` are dropped, so consumers see an unset key
    as absent (dataclass defaults apply where they exist) rather than as
    ``None``.

    The overlay applies to every load, including a script's explicit
    ``--config``: the local values belong to the machine, not to the chosen
    base config, so a variant config still picks them up and the overlay
    wins on conflict.

    Args:
        name: Logical config name -- the overlay section key, and the stem
            of the default base file ``configs/<name>.yaml``.
        path: Base YAML path; defaults to the committed
            ``configs/<name>.yaml`` next to this module.
        require: Dotted key paths (relative to the config root) that this
            caller needs, e.g. ``'camera_config.laser_port'``.

    Returns:
        The layered configuration.

    Raises:
        LocalConfigError: If a required key is missing or unset, or if the
            overlay's ``name`` section is not a mapping.
    """
    base_path = path or os.path.join(_CONFIGS_DIR, f"{name}.yaml")
    config = dict(gg.load_configuration(base_path))
    if os.path.exists(LOCAL_CONFIG_PATH):
        overlay = dict(gg.load_configuration(LOCAL_CONFIG_PATH)).get(name)
        if overlay is not None:
            if not isinstance(overlay, dict):
                raise LocalConfigError(
                    f"Section '{name}' in {LOCAL_CONFIG_PATH} must be a "
                    "mapping mirroring the base config, got "
                    f"{type(overlay).__name__}."
                )
            config = deep_merge(config, overlay)
    config = prune_nulls(config)
    require_local_values(config, name, require)
    return gg.PrettyConfig(config)


def resolve_device_or_exit(
    cls: type, kind: str, *, channel: bool = False
) -> str:
    """Return the first detected serial port or CAN channel, or exit.

    Args:
        cls: Hardware class exposing the requested discovery classmethod.
        kind: Human-readable device description for the log messages.
        channel: Use ``detect_channel()`` instead of ``detect_port()``.

    Returns:
        The first detected device (a serial port path or CAN channel index,
        whichever the class reports).

    Raises:
        SystemExit: If no device is detected.
    """
    devices = cls.detect_channel() if channel else cls.detect_port()
    if not devices:
        logger.error(f"No {kind} detected.")
        raise SystemExit(1)
    logger.info(f"Detected {kind}: {devices[0]}")
    return devices[0]


class PacedLoop:
    """Pace a polling loop at a fixed rate without busy-spinning.

    Usage::

        pace = PacedLoop(rate_hz=30.0)
        while running:
            if not pace.ready():
                continue
            ...  # runs at most rate_hz times per second

    ``ready()`` sleeps ``PACING_SLEEP_S`` and returns False until the next
    tick is due, then advances the schedule and returns True. The schedule
    is absolute (each tick is ``period`` after the previous one), so a slow
    iteration does not shift every later tick.

    All timestamps (``t0``, the tick schedule) come from
    ``time.perf_counter()``, the highest-resolution monotonic clock:
    ``time()``/``monotonic()`` are ~15 ms coarse on Windows, so two ticks
    of a 30 Hz loop could read identical values -- a zero dt for any rate
    math a caller derives from consecutive ticks. Callers deriving per-tick
    timings should read the same clock.
    """

    def __init__(self, rate_hz: float) -> None:
        """Start the schedule; the first tick is due immediately.

        Args:
            rate_hz: Target iteration rate in Hz (must be > 0).

        Raises:
            ValueError: If ``rate_hz`` is not positive.
        """
        if rate_hz <= 0:
            raise ValueError(f"rate_hz must be > 0, got {rate_hz}")
        self.period = 1.0 / rate_hz
        self.t0 = time.perf_counter()
        self._next = self.t0

    def ready(self) -> bool:
        """Sleep briefly until the next tick is due; True when it is."""
        if time.perf_counter() < self._next:
            time.sleep(PACING_SLEEP_S)
            return False
        self._next += self.period
        return True


@dataclass
class MotorSpec:
    """Per-motor sinusoid: ``bias + ampl * sin(2*pi*freq*t)``.

    Bias and amplitude use RPM for speed, mA for current, and turns for position.
    """

    motor_id: int
    bias_rpm: float
    ampl_rpm: float = 0.0
    freq_hz: float = 0.0


def validate_motor_peaks(
    specs: Sequence[MotorSpec], limits: dict[int, float]
) -> None:
    """Reject requested sinusoid peaks outside each motor's RPM limit.

    Args:
        specs: Requested motor profiles.
        limits: Maximum RPM keyed by motor ID.

    Raises:
        ValueError: If a requested peak exceeds the configured limit.
    """
    for spec in specs:
        peak = abs(spec.bias_rpm) + abs(spec.ampl_rpm)
        limit = limits[spec.motor_id]
        if peak > limit:
            raise ValueError(
                f"Motor {spec.motor_id}: peak speed {peak:.1f} RPM exceeds "
                f"max_actuation_speed {limit:.1f} RPM. "
                "Reduce bias_rpm or ampl_rpm."
            )


def parse_motor_spec(item: str) -> MotorSpec:
    """Parse ``'ID=BIAS[:AMPL[:FREQ_HZ]]'`` into a MotorSpec.

    Examples:
        '1=60'          motor 1, constant 60 RPM
        '2=-60'         motor 2, constant -60 RPM
        '3=0:100:1.0'   motor 3, 0 RPM bias + 100*sin(2*pi*1*t) RPM
        '4=50:30:2.0'   motor 4, 50 RPM bias + 30*sin(2*pi*2*t) RPM

    Args:
        item: The CLI argument to parse.

    Returns:
        The parsed spec.

    Raises:
        argparse.ArgumentTypeError: If the spec is malformed.
    """
    if "=" not in item:
        raise argparse.ArgumentTypeError(
            "Expected MOTOR_ID=BIAS[:AMPL[:FREQ_HZ]], "
            "e.g. 1=60 or 2=0:100:1.0"
        )
    motor_s, rest = item.split("=", 1)
    parts = rest.split(":")
    if len(parts) > 3:
        raise argparse.ArgumentTypeError(
            "Motor spec accepts at most three values."
        )
    try:
        spec = MotorSpec(
            motor_id=int(motor_s),
            bias_rpm=float(parts[0]),
            ampl_rpm=float(parts[1]) if len(parts) > 1 else 0.0,
            freq_hz=float(parts[2]) if len(parts) > 2 else 0.0,
        )
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Invalid motor spec '{item}': {e}"
        ) from e
    if not all(
        math.isfinite(v) for v in (spec.bias_rpm, spec.ampl_rpm, spec.freq_hz)
    ):
        raise argparse.ArgumentTypeError(
            "Motor reference and frequency must be finite."
        )
    return spec


def validate_ranges(ranges: list[float]) -> None:
    """Raise ValueError if delay ranges are not sorted in ascending order.

    Args:
        ranges: List of delay thresholds in seconds.

    Raises:
        ValueError: If ranges are not sorted.
    """
    if ranges != sorted(ranges):
        raise ValueError(
            f"Delay ranges must be sorted in ascending order. Got: {ranges}"
        )


def classify_delays(delays: list[float], ranges: list[float]) -> list[int]:
    """Bin delays into buckets defined by the given threshold ranges.

    Args:
        delays: Delay samples in seconds.
        ranges: Sorted bucket thresholds in seconds.

    Returns:
        Per-bucket counts: one bucket below each threshold plus a final
        bucket for samples at or above the last threshold.
    """
    counters = [0] * (len(ranges) + 1)
    for delay in delays:
        idx = len(ranges)
        for i, threshold in enumerate(ranges):
            if delay < threshold:
                idx = i
                break
        counters[idx] += 1
    return counters


def log_series(
    metrics_logger: Any, metric_name: str, values: list[float]
) -> None:
    """Record a complete measurement series without a per-sample replay.

    Every sample is kept: the series is emitted once as a goggles
    histogram (a single event carrying all samples; the W&B handler bins
    it), persisted verbatim as ``SERIES_DIR/<timestamp>_<metric_name>.npy``,
    and that file is uploaded as a run artifact. This replaces logging one
    scalar per sample, which floods W&B at the 15k samples a run collects.

    Args:
        metrics_logger: A goggles logger created with ``with_metrics=True``.
        metric_name: Series name (also the artifact/file stem).
        values: The sample series, in the unit to be recorded.
    """
    series = np.asarray(values, dtype=np.float64)
    metrics_logger.histogram(series, step=0, name=metric_name)

    SERIES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = SERIES_DIR / f"{stamp}_{metric_name}.npy"
    np.save(path, series)
    metrics_logger.artifact(
        {"path": str(path), "name": metric_name, "type": "measurement_series"},
        step=0,
    )
    metrics_logger.info(
        f"Full {metric_name} series ({series.size} samples) saved to {path}"
    )


def log_delay_statistics(
    metrics_logger: Any,
    *,
    title: str,
    delays: list[float],
    ranges: list[float],
    metric_name: str,
) -> None:
    """Log delay summary stats + range distribution; record the full series.

    Args:
        metrics_logger: A goggles logger created with ``with_metrics=True``.
        title: Section title for the summary block.
        delays: Delay samples in seconds.
        ranges: Sorted bucket thresholds in seconds.
        metric_name: Series name for ``log_series``, recorded in ms.

    Raises:
        ValueError: If ``ranges`` is not sorted.
    """
    validate_ranges(ranges)
    metrics_logger.info(f"=== {title} ===")
    metrics_logger.info(f"Total measurements: {len(delays)}")
    if not delays:
        metrics_logger.info("No measurements recorded.")
        return

    metrics_logger.info(f"Min: {min(delays) * 1000:.3f} ms")
    metrics_logger.info(f"Max: {max(delays) * 1000:.3f} ms")
    metrics_logger.info(f"Mean: {mean(delays) * 1000:.3f} ms")
    metrics_logger.info(f"Median: {median(delays) * 1000:.3f} ms")
    std_ms = (stdev(delays) if len(delays) > 1 else 0.0) * 1000
    metrics_logger.info(f"Std dev: {std_ms:.3f} ms")

    counters = classify_delays(delays, ranges)
    metrics_logger.info("--- Range distribution ---")
    for i, threshold in enumerate(ranges):
        if i == 0:
            metrics_logger.info(f"  < {threshold * 1000:.3f} ms: {counters[i]}")
        else:
            metrics_logger.info(
                f"  [{ranges[i - 1] * 1000:.3f}, "
                f"{threshold * 1000:.3f}) ms: {counters[i]}"
            )
    metrics_logger.info(f"  >= {ranges[-1] * 1000:.3f} ms: {counters[-1]}")

    log_series(metrics_logger, metric_name, [delay * 1000 for delay in delays])


def save_gray(path: str, image: Any) -> None:
    """Save a grayscale image as an 8-bit PNG (headless, no display).

    Args:
        path: Destination file path.
        image: Image array; values are clipped to [0, 255].
    """
    # Imported lazily so harness users without the vision stack never load
    # OpenCV just to pace a motor loop -- deliberately trips PLC0415.
    import cv2  # noqa: PLC0415

    cv2.imwrite(path, np.clip(image, 0, 255).astype(np.uint8))

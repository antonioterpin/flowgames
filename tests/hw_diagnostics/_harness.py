"""Shared conventions for the diagnostic scripts under ``tests/``.

Every hardware/sim diagnostic repeats the same scaffolding: attach a console
handler so goggles records reach the terminal, detect a device or die, pace a
command loop without busy-spinning, parse per-motor CLI specs, summarize a
delay series, and attach W&B. This module is the single copy of that
scaffolding; the scripts import from here instead of drifting apart.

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
from dataclasses import dataclass
from statistics import mean, median, stdev
from typing import Any

import goggles as gg

from flowgames.settings import WANDB_PROJECT

logger = gg.get_logger(
    "flowgames.hw_diagnostics",
    scope="flowgames.hw_diagnostics",
)

# One pacing sleep for every polling loop in the diagnostics family. The
# scripts historically diverged between 1e-5 and 1e-4 with no rationale;
# 1e-4 s is the single value: Linux wakeup granularity is ~50-100 us, so a
# shorter sleep only multiplies syscalls without improving timing, while
# 100 us of pacing slack is negligible against the 30 Hz control periods
# these loops run at.
PACING_SLEEP_S = 1e-4

# Cap on per-sample scalar replays to W&B. Runs collect up to 15k samples
# per metric; replaying every one floods W&B, so series are subsampled to
# at most this many evenly-strided points.
MAX_SCALAR_SAMPLES = 1000


def attach_console_logger(scope: str = "flowgames") -> None:
    """Attach the shared console handler so log records reach the terminal.

    Call this once at CLI entry (never at import time -- it starts the
    goggles host).

    Args:
        scope: Scope subtree to surface on the console.
    """
    gg.attach(
        gg.ConsoleHandler(name="flowgames.console", level=gg.INFO),
        scopes=[scope],
    )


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


def resolve_device_or_exit(cls: type, kind: str) -> str:
    """Return the first device detected by ``cls.detect_port()`` or exit.

    Args:
        cls: Hardware class exposing a ``detect_port()`` classmethod.
        kind: Human-readable device description for the log messages.

    Returns:
        The first detected device (a serial port path or CAN channel index,
        whichever the class reports).

    Raises:
        SystemExit: If no device is detected.
    """
    devices = cls.detect_port()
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
    """Per-motor sinusoid: ``bias + ampl * sin(2*pi*freq*t)`` in RPM."""

    motor_id: int
    bias_rpm: float
    ampl_rpm: float = 0.0
    freq_hz: float = 0.0


def parse_motor_spec(item: str) -> MotorSpec:
    """Parse ``'ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]]'`` into a MotorSpec.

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
            "Expected MOTOR_ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]], "
            "e.g. 1=60 or 2=0:100:1.0"
        )
    motor_s, rest = item.split("=", 1)
    parts = rest.split(":")
    try:
        return MotorSpec(
            motor_id=int(motor_s),
            bias_rpm=float(parts[0]),
            ampl_rpm=float(parts[1]) if len(parts) > 1 else 0.0,
            freq_hz=float(parts[2]) if len(parts) > 2 else 0.0,
        )
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Invalid motor spec '{item}': {e}"
        ) from e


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


def replay_scalars(
    metrics_logger: Any, metric_name: str, values: list[float]
) -> None:
    """Replay a sample series to W&B, subsampled to a bounded count.

    An evenly-strided subsample keeps the shape of the series while capping
    the upload at ``MAX_SCALAR_SAMPLES`` points; ``step`` stays the original
    sample index so the x-axis is unchanged.

    Args:
        metrics_logger: A goggles logger created with ``with_metrics=True``.
        metric_name: Scalar metric name.
        values: The sample series, in the unit to be logged.
    """
    stride = max(1, math.ceil(len(values) / MAX_SCALAR_SAMPLES))
    for idx in range(0, len(values), stride):
        metrics_logger.scalar(name=metric_name, value=values[idx], step=idx)


def log_delay_statistics(
    metrics_logger: Any,
    *,
    title: str,
    delays: list[float],
    ranges: list[float],
    metric_name: str,
) -> None:
    """Log delay summary stats + range distribution; replay scalars to W&B.

    Args:
        metrics_logger: A goggles logger created with ``with_metrics=True``.
        title: Section title for the summary block.
        delays: Delay samples in seconds.
        ranges: Sorted bucket thresholds in seconds.
        metric_name: Scalar metric name for the (subsampled) replay, in ms.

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

    replay_scalars(
        metrics_logger, metric_name, [delay * 1000 for delay in delays]
    )


def save_gray(path: str, image: Any) -> None:
    """Save a grayscale image as an 8-bit PNG (headless, no display).

    Args:
        path: Destination file path.
        image: Image array; values are clipped to [0, 255].
    """
    # Imported lazily so harness users without the vision stack never load
    # OpenCV/numpy just to pace a motor loop -- deliberately trips PLC0415.
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    cv2.imwrite(path, np.clip(image, 0, 255).astype(np.uint8))

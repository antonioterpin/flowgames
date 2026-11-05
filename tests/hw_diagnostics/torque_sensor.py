r"""Torque sensor debugging and analysis CLI.

This unified script provides multiple tools to inspect, record, and stress-test
the GSV3 torque sensor used in FlowGames.

Available modes: raw, filtered, raw-filtered, delay, outliers-threshold,
outliers-statistics, reset-cycle, record.

Running concurrent instances (e.g. one per sensor): goggles routes logs
through a single shared per-user socket, so give each process its own with
``GOGGLES_SOCKET`` to avoid cross-talk, e.g.::

    GOGGLES_SOCKET=/run/user/$UID/gg-a.sock python -m \
        tests.hw_diagnostics.torque_sensor raw --port /dev/ttyUSB0

(Use ``GOGGLES_SOCKET`` to isolate concurrent runs.)
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import signal
import time
from collections import deque
from dataclasses import dataclass
from statistics import mean, median, stdev
from typing import Any

import goggles as gg
import numpy as np
from serial import SerialException

from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from flowgames.settings import WANDB_PROJECT
from flowgames.torque.gsv3.hw import TorqueSensorGSV
from flowgames.torque.torque_sensor import TorqueSensorConfig
from tests.hw_diagnostics._harness import (
    default_config_path,
    load_local_config,
    validate_ranges,
)

logger = gg.get_logger(
    "flowgames.hw_diagnostics.torque_sensor",
    scope="flowgames.hw_diagnostics",
    with_metrics=True,
)

DEFAULT_CONFIG = default_config_path(
    __file__,
    "..",
    "..",
    "src",
    "experiments",
    "shared",
    "configs",
    "torque_sensor.yaml",
)

# Global variable: delay ranges in seconds (must be sorted)
# Example: [0.0003, 0.01] creates ranges: <0.0003, [0.0003-0.01), >=0.01
DELAY_RANGES = [0.0003, 0.01]


class _StopRequest:
    """Cooperative stop flag toggled by SIGINT/SIGTERM."""

    def __init__(self) -> None:
        self.requested = False

    def __call__(self, _signum: int, _frame: Any) -> None:
        """Request a graceful stop."""
        self.requested = True


@dataclass
class SensorSession:
    """Everything a single-sensor CLI handler needs to run its mode."""

    sensor: TorqueSensorGSV
    config: dict
    torque_config: TorqueSensorConfig


@dataclass(frozen=True)
class CycleStats:
    """Summary statistics for one sampling cycle."""

    cycle_idx: int
    started_at_s: float
    duration_s: float
    datarate_hz: int
    reads_total: int
    meas_valid: int
    meas_none: int
    meas_nan: int
    mean: float
    std: float
    min: float
    max: float
    effective_hz: float
    stop_ok: bool
    close_ok: bool
    error: str | None


def _sample_loop(
    sensor: TorqueSensorGSV,
    seconds: float,
    target_hz: int,
    stop: _StopRequest,
) -> tuple[np.ndarray, int, int]:
    """Sample measurements from the sensor for a given duration and target rate.

    Args:
        sensor: Initialized TorqueSensorGSV object.
        seconds: Total duration to sample for (in seconds).
        target_hz: Target sampling rate in Hz.
        stop: Cooperative stop flag; sampling ends when it is requested.

    Returns:
        A tuple of (values, none_count, reads_total) where:
        - values: A numpy array of sampled measurements (NaN where measurement
        was None).
        - none_count: Total count of None measurements received.
        - reads_total: Total number of read_measurement calls made.
    """
    dt = 1.0 / max(1, target_hz)
    t0 = time.perf_counter()
    t_next = t0

    values: list[float] = []
    none_count = 0
    reads_total = 0

    while (time.perf_counter() - t0) < seconds and not stop.requested:
        meas = sensor.read_measurement()
        reads_total += 1

        if meas is None:
            none_count += 1
            values.append(np.nan)
        else:
            values.append(float(meas))

        t_next += dt
        sleep_s = t_next - time.perf_counter()
        if sleep_s > 0:
            time.sleep(sleep_s)

    return np.asarray(values, dtype=np.float64), none_count, reads_total


def print_range_distribution(
    name: str,
    values: list[float],
    ranges: list[float],
    *,
    unit_scale: float = 1.0,
    unit: str = "",
) -> None:
    """Print histogram-like distribution of values across threshold ranges.

    Example ranges=[0.0003, 0.01] ->
        <0.0003
        [0.0003,0.01)
        >=0.01

    Args:
        name: Name of the metric (for logging).
        values: List of values to classify.
        ranges: List of threshold values (must be sorted in ascending order).
        unit_scale: Scale factor to apply to values when printing (e.g., 1000 to
        convert seconds to milliseconds).
        unit: Unit string to append when printing values (e.g., "ms").
    """
    if not values:
        logger.info(f"No {name} data available for range distribution.")
        return

    validate_ranges(ranges)

    # Build counters
    counters = [0] * (len(ranges) + 1)

    for v in values:
        idx = len(ranges)
        for i, thr in enumerate(ranges):
            if v < thr:
                idx = i
                break
        counters[idx] += 1

    logger.info(f"=== {name} Range Distribution ===")

    for i, thr in enumerate(ranges):
        if i == 0:
            logger.info(f"< {thr*unit_scale:.3f} {unit}: {counters[i]}")
        else:
            lo = ranges[i - 1] * unit_scale
            hi = thr * unit_scale
            logger.info(f"[{lo:.3f}, {hi:.3f}) {unit}: {counters[i]}")

    logger.info(f">= {ranges[-1]*unit_scale:.3f} {unit}: {counters[-1]}")


def print_basic_stats(
    name: str,
    values: list[float],
    unit_scale: float = 1.0,
    unit: str = "",
) -> None:
    """Pretty-print common statistics.

    Args:
        name: Name of the metric (for logging).
        values: List of values to analyze.
        unit_scale: Scale factor to apply to values when printing (e.g., 1000 to
        convert seconds to milliseconds).
        unit: Unit string to append when printing values (e.g., "ms").
    """
    if not values:
        logger.info(f"No {name} data collected.")
        return

    logger.info(f"=== {name} Statistics ===")
    logger.info(f"Count: {len(values)}")
    logger.info(f"Min: {min(values)*unit_scale:.6f} {unit}")
    logger.info(f"Max: {max(values)*unit_scale:.6f} {unit}")
    logger.info(f"Mean: {mean(values)*unit_scale:.6f} {unit}")
    logger.info(f"Median: {median(values)*unit_scale:.6f} {unit}")
    std = (stdev(values) if len(values) > 1 else 0.0) * unit_scale
    logger.info(f"Std: {std:.6f} {unit}")


def _resolve_port(config: dict, detect_port: bool, port: str | None) -> None:
    """Resolve which serial port to use, mutating config["port"] in place.

    Priority: an explicit ``port`` wins; otherwise ``--detect-port`` resolves
    the data interface of the first detected sensor; otherwise the configured
    port is kept as a fallback.

    Args:
        config: Loaded torque-sensor configuration (mutated in place).
        detect_port: Whether to auto-detect the sensor port.
        port: Explicit port override, or None.

    Raises:
        SystemExit: If detection is requested but no sensor is found.
    """
    if port is not None:
        config["port"] = port
        logger.info(f"Using torque sensor port: {port}")
    elif detect_port:
        ports = TorqueSensorGSV.detect_port()
        if not ports:
            raise SystemExit("No GSV3 sensor detected.")
        config["port"] = ports[0]
        logger.info(f"Detected torque sensor port: {ports[0]}")


def _start_sensor(config: dict) -> tuple[TorqueSensorGSV, TorqueSensorConfig]:
    """Open, configure, zero, and start a sensor on config["port"].

    Returns:
        The started sensor together with the ``TorqueSensorConfig`` it was
        built from -- one object, so callers never filter through a config
        different from the sensor's own.
    """
    torque_config = TorqueSensorConfig.from_config(config)
    try:
        sensor = TorqueSensorGSV(torque_config)
    except SerialException as e:
        logger.error(
            f"Failed to initialize torque sensor on {config['port']}: {e}"
        )
        raise

    sensor.set_datarate(config["measure_hz"])
    sensor.set_zero()
    sensor.start()
    return sensor, torque_config


def _init_sensor(
    config_path: str,
    detect_port: bool = False,
    port: str | None = None,
    datarate: int | None = None,
) -> SensorSession:
    """Initialize one torque sensor and return its session."""
    # The config's fallback port is only consumed when neither --detect-port
    # nor --port resolves the device.
    require = () if (detect_port or port is not None) else ("port",)
    config = load_local_config(
        "torque_sensor", path=config_path, require=require
    )
    _resolve_port(config, detect_port, port)
    if datarate is not None:
        config["measure_hz"] = datarate
    sensor, torque_config = _start_sensor(config)
    return SensorSession(
        sensor=sensor, config=config, torque_config=torque_config
    )


def _init_all_sensors(
    config_path: str,
    datarate: int | None = None,
) -> list[tuple[str, TorqueSensorGSV]]:
    """Start every detected sensor; return (port, sensor) pairs.

    Raises:
        SystemExit: If no sensor is detected.
    """
    config = load_local_config("torque_sensor", path=config_path)
    if datarate is not None:
        config["measure_hz"] = datarate
    ports = TorqueSensorGSV.detect_port()
    if not ports:
        raise SystemExit("No GSV3 sensor detected.")

    logger.info(f"Detected {len(ports)} torque sensor(s): {ports}")
    sensors: list[tuple[str, TorqueSensorGSV]] = []
    for port in ports:
        sensor, _ = _start_sensor({**config, "port": port})
        sensors.append((port, sensor))
    return sensors


def cmd_all_raw(sensors: list[tuple[str, TorqueSensorGSV]]) -> None:
    """Stream raw measurements from every detected sensor, tagged by port.

    A silent sensor shows ``None`` while a live one shows values, so this is
    the quickest way to see which physical sensors are actually streaming.
    """
    logger.info("Starting multi-sensor raw read loop. Ctrl+C to stop.")
    try:
        while True:
            readings = [
                f"{port}={sensor.read_measurement()}"
                for port, sensor in sensors
            ]
            logger.info(" | ".join(readings))
    except KeyboardInterrupt:
        pass
    finally:
        for port, sensor in sensors:
            try:
                sensor.stop()
            except SerialException as e:
                logger.error(
                    f"Failed to stop the sensor on {port}: {e} -- its "
                    "stream may still be running."
                )


def cmd_raw(session: SensorSession, args: argparse.Namespace) -> None:
    """Read raw torque measurements continuously."""
    sensor = session.sensor
    logger.info("Starting raw torque read loop.")

    try:
        while True:
            t = time.perf_counter()
            measurement = sensor.read_measurement()
            delay = time.perf_counter() - t

            if measurement is None:
                logger.warning("Received None measurement.")
                continue

            logger.info(
                f"Measurement: {measurement}, \nDelay: {delay*1000:.6f} ms"
            )

    except KeyboardInterrupt:
        # Treat Ctrl+C as normal exit signal for this command
        pass
    finally:
        sensor.stop()


def cmd_filtered(session: SensorSession, args: argparse.Namespace) -> None:
    """Read filtered torque measurements continuously."""
    sensor = session.sensor
    filter_fn = gg.filters.create_concat_filter(
        session.torque_config.filter_configs
    )

    logger.info("Starting filtered torque read loop.")

    try:
        while True:
            t = time.perf_counter()
            measurement = sensor.read_measurement()

            if measurement is None:
                logger.warning("Received None measurement.")
                continue

            filtered_measurement = filter_fn(np.array([measurement])).item()
            delay = time.perf_counter() - t

            logger.info(
                f"Filtered Measurement: {filtered_measurement}, "
                f"\nDelay: {delay*1000:.6f} ms"
            )

    except KeyboardInterrupt:
        pass
    finally:
        sensor.stop()


def cmd_raw_filtered(session: SensorSession, args: argparse.Namespace) -> None:
    """Read raw and filtered torque measurements on separate lines."""
    sensor = session.sensor
    filter_fn = gg.filters.create_concat_filter(
        session.torque_config.filter_configs
    )

    logger.info("Starting raw+filtered torque read loop.")

    try:
        while True:
            t = time.perf_counter()
            measurement = sensor.read_measurement()
            delay = time.perf_counter() - t

            if measurement is None:
                logger.warning("Received None measurement.")
                continue

            filtered_measurement = filter_fn(np.array([measurement])).item()
            logger.info(f"Raw Measurement: {measurement}")
            logger.info(f"Filtered Measurement: {filtered_measurement}")
            logger.info(f"Delay: {delay*1000:.6f} ms")

    except KeyboardInterrupt:
        pass
    finally:
        sensor.stop()


def cmd_delay(session: SensorSession, args: argparse.Namespace) -> None:
    """Measure delay statistics of torque readings."""
    sensor = session.sensor
    validate_ranges(DELAY_RANGES)

    logger.info("Starting torque sensor delay measurement.")
    logger.info(f"Verbose mode: {args.verbose}")
    logger.info(f"Delay ranges (seconds): {DELAY_RANGES}")

    counter: int = 0
    delays: list[float] = []

    try:
        while True:
            counter += 1

            if args.delay > 0:
                time.sleep(args.delay)

            t = time.perf_counter()
            measurement = sensor.read_measurement()
            delay = time.perf_counter() - t

            if measurement is None:
                logger.info(
                    f"delay for failed measurement: {delay*1000:.6f} ms"
                )
                continue

            delays.append(delay)

            if args.verbose:
                logger.info(
                    f"Measurement: {measurement}, Delay: {delay*1000:.6f} ms"
                )

            if counter >= args.total_measurements:
                logger.info(
                    f"Reached {args.total_measurements} measurements, stopping."
                )
                break

    except KeyboardInterrupt:
        logger.info("Stopping measurement collection (KeyboardInterrupt).")

    finally:
        sensor.stop()

        print_basic_stats("Delay", delays, unit_scale=1000.0, unit="ms")
        print_range_distribution(
            "Delay",
            delays,
            DELAY_RANGES,
            unit_scale=1000.0,
            unit="ms",
        )


def _rolling_sigma_outliers(
    measurements: list[float], buffer_size: int
) -> dict[int, dict[str, int]]:
    """Classify each sample by how many rolling sigmas it deviates.

    Returns:
        Counts keyed by sigma level (1/2/3), each with positive/negative
        sub-counts.
    """
    outlier_counts: dict[int, dict[str, int]] = {
        1: {"positive": 0, "negative": 0},
        2: {"positive": 0, "negative": 0},
        3: {"positive": 0, "negative": 0},
    }
    buffer: deque[float] = deque(maxlen=buffer_size)

    for m in measurements:
        buffer.append(m)
        if len(buffer) < 2:
            continue

        mu = mean(buffer)
        sigma = stdev(buffer)
        if sigma == 0:
            continue

        n_sigma = abs(m - mu) / sigma
        sign = "positive" if m > mu else "negative"

        if n_sigma >= 3:
            outlier_counts[3][sign] += 1
        elif n_sigma >= 2:
            outlier_counts[2][sign] += 1
        elif n_sigma >= 1:
            outlier_counts[1][sign] += 1

    return outlier_counts


def cmd_outliers_statistics(
    session: SensorSession, args: argparse.Namespace
) -> None:
    """Rolling-buffer sigma-based outlier analysis."""
    sensor = session.sensor
    logger.info("Starting rolling-buffer outlier statistics.")
    logger.info(f"Buffer size: {args.buffer_size}")
    logger.info(f"Total measurements: {args.total_measurements}")
    logger.info(f"Delay between measurements: {args.delay} s")

    measurements: list[float] = []
    counter = 0
    none_count = 0

    try:
        while True:
            if args.delay > 0:
                time.sleep(args.delay)

            measurement = sensor.read_measurement()
            if measurement is None:
                none_count += 1
                continue

            counter += 1
            measurements.append(measurement)

            if counter >= args.total_measurements:
                logger.info("Reached measurement limit.")
                break

    except KeyboardInterrupt:
        logger.info("Stopping measurement collection (KeyboardInterrupt).")

    finally:
        sensor.stop()

        logger.info("=== Analyzing Outliers ===")
        logger.info(f"Collected: {len(measurements)}")
        logger.info(f"None values: {none_count}")

        if len(measurements) < 2:
            return

        outlier_counts = _rolling_sigma_outliers(measurements, args.buffer_size)

        logger.info("=== Outlier Statistics ===")
        for k in (1, 2, 3):
            pos = outlier_counts[k]["positive"]
            neg = outlier_counts[k]["negative"]
            logger.info(f"{k}-sigma: +{pos} / -{neg} (total {pos+neg})")

        print_basic_stats("Measurement", measurements)


def cmd_outliers_threshold(
    session: SensorSession, args: argparse.Namespace
) -> None:
    """Detect outliers using absolute threshold."""
    sensor = session.sensor
    logger.info("Starting torque measurement collection (threshold-based).")
    logger.info(f"Threshold: {args.threshold}")
    logger.info(f"Total measurements: {args.total_measurements}")
    logger.info(f"Delay between measurements: {args.delay} s")

    measurements: list[float] = []
    outlier_positive = 0
    outlier_negative = 0
    none_count = 0
    counter = 0  # valid (non-None) measurements

    try:
        while True:
            if args.delay > 0:
                time.sleep(args.delay)

            measurement = sensor.read_measurement()
            if measurement is None:
                none_count += 1
                continue

            m = float(measurement)
            measurements.append(m)
            counter += 1

            if abs(m) > args.threshold:
                if m > 0:
                    outlier_positive += 1
                else:
                    outlier_negative += 1

            if counter >= args.total_measurements:
                logger.info(
                    f"Reached {args.total_measurements} measurements, stopping."
                )
                break

    except KeyboardInterrupt:
        logger.info("Stopping measurement collection (KeyboardInterrupt).")

    finally:
        sensor.stop()

        logger.info("=== Threshold-Based Outlier Analysis ===")
        logger.info(f"Total measurements: {len(measurements)}")
        logger.info(f"None values: {none_count}")
        logger.info(f"Threshold: {args.threshold}")

        if measurements:
            total_outliers = outlier_positive + outlier_negative
            outlier_percentage = (total_outliers / len(measurements)) * 100.0

            logger.info(
                f"Positive outliers (>{args.threshold}): {outlier_positive}"
            )
            logger.info(
                f"Negative outliers (<-{args.threshold}): {outlier_negative}"
            )
            logger.info(
                f"Total outliers: {total_outliers} ({outlier_percentage:.2f}%)"
            )

            print_basic_stats("Measurement", measurements)
        else:
            logger.info(
                "No valid measurements collected (all reads returned None)."
            )


def _build_cycle_stats(
    *,
    cycle_idx: int,
    cycle_t0: float,
    datarate: int,
    values: np.ndarray,
    none_count: int,
    reads_total: int,
    stop_ok: bool,
    close_ok: bool,
    err: str | None,
) -> CycleStats:
    """Summarize one reset cycle into a CycleStats record."""
    duration_s = time.perf_counter() - cycle_t0
    meas_nan = int(np.sum(np.isnan(values))) if values.size else 0
    meas_valid = int(np.sum(~np.isnan(values))) if values.size else 0
    has_valid = meas_valid > 0
    return CycleStats(
        cycle_idx=cycle_idx,
        started_at_s=float(cycle_t0),
        duration_s=float(duration_s),
        datarate_hz=datarate,
        reads_total=int(reads_total),
        meas_valid=meas_valid,
        meas_none=int(none_count),
        meas_nan=meas_nan,
        mean=float(np.nanmean(values)) if has_valid else float("nan"),
        std=float(np.nanstd(values)) if has_valid else float("nan"),
        min=float(np.nanmin(values)) if has_valid else float("nan"),
        max=float(np.nanmax(values)) if has_valid else float("nan"),
        effective_hz=float(reads_total / max(1e-9, duration_s)),
        stop_ok=bool(stop_ok),
        close_ok=bool(close_ok),
        error=err,
    )


def _log_cycle(stats: CycleStats) -> None:
    """Log one cycle's summary line and its scalar metrics."""
    logger.info(
        f"[cycle {stats.cycle_idx}] "
        f"valid={stats.meas_valid}/{stats.reads_total} "
        f"none={stats.meas_none} nan={stats.meas_nan} "
        f"mean={stats.mean:.6g} std={stats.std:.6g} "
        f"eff_hz={stats.effective_hz:.2f} "
        f"stop_ok={stats.stop_ok} close_ok={stats.close_ok} "
        f"err={stats.error}"
    )
    step = stats.cycle_idx
    logger.scalar("reads_total", stats.reads_total, step=step)
    logger.scalar("meas_valid", stats.meas_valid, step=step)
    logger.scalar("meas_none", stats.meas_none, step=step)
    logger.scalar("meas_nan", stats.meas_nan, step=step)
    logger.scalar("mean", stats.mean, step=step)
    logger.scalar("std", stats.std, step=step)
    logger.scalar("min", stats.min, step=step)
    logger.scalar("max", stats.max, step=step)
    logger.scalar("effective_hz", stats.effective_hz, step=step)
    logger.scalar("duration_s", stats.duration_s, step=step)
    logger.scalar("stop_ok", int(stats.stop_ok), step=step)
    logger.scalar("close_ok", int(stats.close_ok), step=step)
    logger.scalar("error", 1 if stats.error else 0, step=step)


def cmd_reset_cycle(session: SensorSession, args: argparse.Namespace) -> None:
    """Reset-cycle soak test (complex version)."""
    sensor = session.sensor
    stop = _StopRequest()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    # Optional W&B
    if not args.no_wandb:
        handler = gg.WandBHandler(
            project=args.wandb_project,
            run_name=args.wandb_run_name,
            entity=args.wandb_entity,
        )
        gg.attach(handler, scopes=["flowgames"])

    t_end = time.perf_counter() + args.hours * 3600.0
    cycle_idx = 0

    logger.info(
        "[reset-cycle] "
        f"hours={args.hours} period={args.period}s "
        f"sample={args.sample_seconds}s datarate={args.datarate}Hz"
    )

    while time.perf_counter() < t_end and not stop.requested:
        cycle_idx += 1
        cycle_t0 = time.perf_counter()
        err: str | None = None
        stop_ok = False
        close_ok = False

        values = np.asarray([], dtype=np.float64)
        none_count = 0
        reads_total = 0

        try:
            sensor.set_datarate(int(args.datarate))
            if args.set_zero:
                sensor.set_zero()

            sensor.start()
            values, none_count, reads_total = _sample_loop(
                sensor, float(args.sample_seconds), int(args.datarate), stop
            )

        except Exception as e:
            err = f"{type(e).__name__}: {e}"

        finally:
            if sensor is not None:
                try:
                    sensor.stop()
                    stop_ok = True
                except Exception as e:
                    err = err or f"{type(e).__name__}: {e}"
                try:
                    # if your driver doesn't implement close(), this will raise
                    # and be captured
                    sensor.close()
                    close_ok = True
                except Exception as e:
                    err = err or f"{type(e).__name__}: {e}"

        stats = _build_cycle_stats(
            cycle_idx=cycle_idx,
            cycle_t0=cycle_t0,
            datarate=int(args.datarate),
            values=values,
            none_count=none_count,
            reads_total=reads_total,
            stop_ok=stop_ok,
            close_ok=close_ok,
            err=err,
        )
        _log_cycle(stats)

        if stop.requested:
            break

        next_cycle_at = cycle_t0 + float(args.period)
        sleep_s = next_cycle_at - time.perf_counter()
        if sleep_s > 0:
            time.sleep(sleep_s)

    logger.info("[reset-cycle] done.")


def _open_record_csv(args) -> tuple[Any, Any]:
    """Open the CSV sink for ``record`` if requested.

    Returns:
        ``(file, writer)`` when ``--store`` is set, else ``(None, None)``.
    """
    if not args.store:
        return None, None

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = args.filename or f"{timestamp}.csv"
    os.makedirs(args.folder, exist_ok=True)
    file_path = os.path.join(args.folder, filename)
    file = open(file_path, mode="w", newline="", encoding="utf-8")
    writer = csv.writer(file)

    cols = ["timestamp_s", "raw"]
    if args.store_filtered:
        cols.append("filtered")
    writer.writerow(cols)

    logger.info(f"Recording to: {file_path}")
    return file, writer


def _print_record(args, raw: float, filtered: float) -> None:
    """Print one raw (and optionally filtered) reading when verbose."""
    if not args.verbose:
        return
    if args.show_filtered:
        logger.info(f"Raw: {raw} | Filtered: {filtered}")
    else:
        logger.info(f"Raw: {raw}")


def cmd_record(session: SensorSession, args: argparse.Namespace) -> None:
    """Record raw torque (and optionally filtered), optionally to CSV."""
    sensor = session.sensor
    filter_fn = gg.filters.create_concat_filter(
        session.torque_config.filter_configs
    )
    file, writer = _open_record_csv(args)

    buffer: list[list[float]] = []
    dt = 1.0 / float(session.config["measure_hz"])

    try:
        with gg.GracefulShutdown() as g:
            while not g.stop:
                measurement = sensor.read_measurement()
                if measurement is None:
                    logger.error("No measurement received.")
                    continue

                raw = float(measurement)
                filtered = float(filter_fn(np.array([raw])).item())
                _print_record(args, raw, filtered)

                if writer is not None:
                    # time(), not perf_counter(): this is a wall-clock
                    # timestamp column in the CSV, not an interval.
                    row = [time.time(), raw]
                    if args.store_filtered:
                        row.append(filtered)
                    buffer.append(row)

                    if len(buffer) >= args.buffer_size:
                        writer.writerows(buffer)
                        buffer.clear()

                time.sleep(dt)

    except KeyboardInterrupt:
        logger.info("Stopping recording (KeyboardInterrupt).")

    finally:
        # Always stop sensor + flush buffer + close file.
        sensor.stop()
        if writer is not None and buffer:
            writer.writerows(buffer)
        if file is not None:
            file.close()


if __name__ == "__main__":
    # Parent parser with common arguments
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument(
        "--detect-port",
        action="store_true",
        help=(
            "Automatically detect the torque sensor port instead of "
            "using the configured one."
        ),
    )
    parent_parser.add_argument(
        "--port",
        type=str,
        default=None,
        help=(
            "Target a specific serial port (overrides config and "
            "--detect-port)."
        ),
    )
    parent_parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Stream raw readings from every detected sensor at once "
            "(raw mode only)."
        ),
    )
    parent_parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=(
            "Path to the torque-sensor config YAML (default: the copy "
            "next to this script, so any working directory works)."
        ),
    )

    parser = argparse.ArgumentParser(prog="torque_sensor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_datarate_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--datarate",
            type=int,
            choices=[1, 10, 50, 100, 500, 1000],
            default=None,
            help="GSV-3 data rate in Hz (overrides config measure_hz).",
        )

    # RAW
    p_raw = sub.add_parser("raw", parents=[parent_parser])
    _add_datarate_arg(p_raw)
    p_raw.set_defaults(func=cmd_raw)

    # FILTERED
    p_filtered = sub.add_parser("filtered", parents=[parent_parser])
    _add_datarate_arg(p_filtered)
    p_filtered.set_defaults(func=cmd_filtered)

    # RAW + FILTERED
    p_raw_filtered = sub.add_parser("raw-filtered", parents=[parent_parser])
    _add_datarate_arg(p_raw_filtered)
    p_raw_filtered.set_defaults(func=cmd_raw_filtered)

    # DELAY
    p_delay = sub.add_parser("delay", parents=[parent_parser])
    p_delay.add_argument("--verbose", action="store_true")
    p_delay.add_argument("--total-measurements", type=int, default=15000)
    p_delay.add_argument("--delay", type=float, default=0.0)
    p_delay.set_defaults(func=cmd_delay)

    # OUTLIERS THRESHOLD
    p_out = sub.add_parser("outliers-threshold", parents=[parent_parser])
    p_out.add_argument("--threshold", type=float, default=0.15)
    p_out.add_argument("--total-measurements", type=int, default=15000)
    p_out.add_argument("--delay", type=float, default=0.0)
    p_out.set_defaults(func=cmd_outliers_threshold)

    # OUTLIERS STATISTICS
    p_out_stats = sub.add_parser("outliers-statistics", parents=[parent_parser])
    p_out_stats.add_argument("--buffer-size", type=int, default=1000)
    p_out_stats.add_argument("--total-measurements", type=int, default=15000)
    p_out_stats.add_argument("--delay", type=float, default=0.0)
    p_out_stats.set_defaults(func=cmd_outliers_statistics)

    # RESET CYCLE
    p_reset = sub.add_parser("reset-cycle", parents=[parent_parser])
    p_reset.add_argument("--hours", type=float, default=12.0)
    p_reset.add_argument("--period", type=float, default=3600.0)
    p_reset.add_argument("--sample-seconds", type=float, default=60.0)
    p_reset.add_argument("--datarate", type=int, default=1000)
    p_reset.add_argument("--set-zero", action="store_true")
    p_reset.add_argument("--no-wandb", action="store_true")
    p_reset.add_argument("--wandb-project", type=str, default=WANDB_PROJECT)
    p_reset.add_argument("--wandb-entity", type=str, default=None)
    p_reset.add_argument("--wandb-run-name", type=str, default=None)
    p_reset.set_defaults(func=cmd_reset_cycle)

    # RECORD (store/verbose/filter)
    p_record = sub.add_parser("record", parents=[parent_parser])
    p_record.add_argument("--store", action="store_true", help="Store to CSV.")
    p_record.add_argument(
        "--folder",
        type=str,
        default="analyses/drag_measurements/",
        help="Output folder.",
    )
    p_record.add_argument(
        "--filename",
        type=str,
        default="",
        help="CSV filename (default: timestamp).",
    )
    p_record.add_argument(
        "--buffer-size",
        type=int,
        default=100,
        help="Rows to buffer before writing.",
    )
    p_record.add_argument(
        "--verbose", action="store_true", help="Verbose printing."
    )
    p_record.add_argument(
        "--show-filtered", action="store_true", help="Print filtered value too."
    )
    p_record.add_argument(
        "--store-filtered",
        action="store_true",
        help="Also store filtered value in CSV.",
    )
    p_record.set_defaults(func=cmd_record)

    args = parser.parse_args()

    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`);
    # the atexit hook removes the record on every clean exit.
    track_current_process("diag:torque_sensor")

    if args.all:
        if args.cmd != "raw":
            parser.error("--all is only supported with the 'raw' mode.")
        sensors = _init_all_sensors(
            args.config, datarate=getattr(args, "datarate", None)
        )
        try:
            cmd_all_raw(sensors)
        finally:
            gg.finish()
    else:
        session = _init_sensor(
            args.config,
            detect_port=args.detect_port,
            port=args.port,
            datarate=getattr(args, "datarate", None),
        )
        try:
            args.func(session, args)
        finally:
            gg.finish()

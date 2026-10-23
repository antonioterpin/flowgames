r"""Bench run of the multielementwing actuator driver on the setup.

Builds ``ActuatorMultiElementWing`` from ``configs/multielementwing.yaml``
and runs these blocks in order, each printing PASS, FAIL or SKIP:

1. Connect, then record the telemetry for a few seconds.
2. Check one feasible and one infeasible target with ``check_target``.
3. Move: the feasible target with ``SET_TARGET``, the infeasible one (the
   firmware refuses it and the setup stays put), then ``MOVE_TO`` back to
   the start pose.
4. Check the poses of the angle-of-attack sweep with ``check_target``.
5. Move: ``MOVE_TO`` the safe pose, stream the sine with one
   ``SET_TARGET`` per control tick while recording the telemetry, then
   ``MOVE_TO`` back to the start pose.
6. Connect again with the ``bands`` section: the driver moves to the home
   pose and tares the load cells, then every coordinate with a band
   narrower than [0, 1] is sent to both band ends with commands -1 and 1,
   and the setup moves home.

Blocks 3, 5 and 6 move the setup and ask for confirmation first;
``--no-motion`` runs blocks 1, 2 and 4 only. On Ctrl-C or an error the
driver holds the setup and stops the stream before the script exits.

Usage:

.. code-block:: console

    $ uv run --frozen python -m \
       tests.hw_diagnostics.multielementwing.actuator_bench --port PORT \
       --no-motion
    $ uv run --frozen python -m \
       tests.hw_diagnostics.multielementwing.actuator_bench --port PORT
    $ uv run --frozen python -m \
       tests.hw_diagnostics.multielementwing.actuator_bench --port PORT \
       --aoa-period 8 --aoa-cycles 1
"""

import argparse
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import goggles as gg
import serial

from flowgames.actuation.hw.multielementwing.actuator import (
    FEEDBACK_NAMES,
    ActuatorMultiElementWing,
    aoa_sine_pose,
    coords_to_command,
)
from flowgames.actuation.hw.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.actuation.hw.multielementwing.protocol import (
    N_COORDS,
    Flag,
    Status,
    Telemetry,
)
from flowgames.logging import attach_console
from tests.hw_diagnostics._harness import (
    PACING_SLEEP_S,
    PacedLoop,
    load_local_config,
)
from tests.hw_diagnostics.multielementwing.protocol_bringup import (
    actuator_values,
    ask_yes_no,
    stream_stats,
)

logger = gg.get_logger(
    "flowgames.hw_diagnostics.multielementwing",
    scope="flowgames.hw_diagnostics",
)

# Statuses of a refused target.
REFUSED = (
    Status.NOT_FINITE,
    Status.OUT_OF_RANGE,
    Status.INFEASIBLE_TARGET,
    Status.INFEASIBLE_PATH,
)


# ─── Settings ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BenchSettings:
    """The ``bench`` section of the config.

    Attributes:
        feedback_s: Seconds of telemetry recorded after connecting.
        rate_tolerance: Allowed relative deviation of the tick rate.
        nudge_index: Coordinate the feasible target changes.
        nudge_step: How much it changes.
        infeasible_pose: A pose the firmware must refuse.
        reach_timeout_s: Time for the feasible target to be reached.
        reach_tolerance: Applied vs. target coordinate when reached.
        settle_s: Telemetry watched after the infeasible target.
        first_frame_timeout_s: Wait for the first frame after connecting.
    """

    feedback_s: float
    rate_tolerance: float
    nudge_index: int
    nudge_step: float
    infeasible_pose: tuple[float, ...]
    reach_timeout_s: float
    reach_tolerance: float
    settle_s: float
    first_frame_timeout_s: float


@dataclass(frozen=True)
class SweepSettings:
    """The ``aoa`` section of the config, after the command-line options.

    Attributes:
        elements: Elements whose ``t`` follows the sine, numbered 1 to 4.
        center: Mean ``t``.
        amplitude: Peak deviation of ``t`` from ``center``.
        period_s: Period of the sine.
        cycles: Periods streamed.
        check_samples: Sine poses checked with ``check_target`` first.
        max_tracking_error: Largest ``|t_applied - t_target|`` that passes.
        max_lag_ticks: Largest lag, in ticks, the tracking analysis tries.
        trailing_ticks: Ticks recorded after the last ``SET_TARGET``, so
            its frame is in the record.
    """

    elements: tuple[int, ...]
    center: float
    amplitude: float
    period_s: float
    cycles: int
    check_samples: int
    max_tracking_error: float
    max_lag_ticks: int
    trailing_ticks: int


@dataclass(frozen=True)
class BandSettings:
    """The ``bands`` section of the config.

    Attributes:
        home_pose: Pose the driver moves to before the tare, 12
            coordinates inside the bands.
        coord_min: Lower band end of each coordinate.
        coord_max: Upper band end of each coordinate.
        tare: Tare the load cells at the home pose. The flow must be off.
    """

    home_pose: tuple[float, ...]
    coord_min: tuple[float, ...]
    coord_max: tuple[float, ...]
    tare: bool


def band_settings(section: dict[str, Any]) -> BandSettings:
    """Read the ``bands`` section.

    Args:
        section: The section as loaded from YAML.

    Returns:
        The settings; the driver config checks the values.
    """
    return BandSettings(
        home_pose=tuple(float(c) for c in section["home_pose"]),
        coord_min=tuple(float(c) for c in section["coord_min"]),
        coord_max=tuple(float(c) for c in section["coord_max"]),
        tare=bool(section["tare"]),
    )


def band_config(
    config: ActuatorConfigMultiElementWing, bands: BandSettings
) -> ActuatorConfigMultiElementWing:
    """The driver config of block 6: ``config`` with home, bands and tare.

    Args:
        config: The driver config of blocks 1 to 5.
        bands: The band settings.

    Returns:
        The new config, validated like any driver config.
    """
    return replace(
        config,
        home_pose=bands.home_pose,
        coord_min=bands.coord_min,
        coord_max=bands.coord_max,
        tare_on_start=bands.tare,
    )


def bench_settings(section: dict[str, Any]) -> BenchSettings:
    """Read the ``bench`` section.

    Args:
        section: The section as loaded from YAML.

    Returns:
        The settings.

    Raises:
        ValueError: If the infeasible pose has not 12 coordinates.
    """
    values = dict(section)
    values["infeasible_pose"] = tuple(
        float(c) for c in values["infeasible_pose"]
    )
    if len(values["infeasible_pose"]) != N_COORDS:
        raise ValueError(f"infeasible_pose needs {N_COORDS} coordinates.")
    return BenchSettings(**values)


def sweep_settings(
    section: dict[str, Any], args: argparse.Namespace
) -> SweepSettings:
    """Read the ``aoa`` section; the ``--aoa-*`` options take precedence.

    Args:
        section: The section as loaded from YAML.
        args: Parsed command line; an option left at None keeps the YAML.

    Returns:
        The settings.
    """
    values = dict(section)
    overrides = {
        "elements": args.aoa_elements,
        "center": args.aoa_center,
        "amplitude": args.aoa_amplitude,
        "period_s": args.aoa_period,
        "cycles": args.aoa_cycles,
    }
    values.update({k: v for k, v in overrides.items() if v is not None})
    values["elements"] = tuple(int(e) for e in values["elements"])
    return SweepSettings(**values)


def parse_elements(text: str) -> tuple[int, ...]:
    """Parse ``--aoa-elements``, e.g. ``"1"`` or ``"1,3"``.

    Args:
        text: Comma-separated element numbers.

    Returns:
        The element numbers.

    Raises:
        argparse.ArgumentTypeError: If an entry is no number from 1 to 4.
    """
    try:
        elements = tuple(int(part) for part in text.split(","))
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"expected element numbers like 1 or 1,3, got {text!r}"
        ) from e
    if not elements or any(not 1 <= e <= N_COORDS // 3 for e in elements):
        raise argparse.ArgumentTypeError(
            f"elements are numbered 1 to {N_COORDS // 3}, got {text!r}"
        )
    return elements


# ─── Helpers without hardware ───────────────────────────────────────────────


def record_new(samples: list[Telemetry], sample: Telemetry | None) -> None:
    """Append ``sample`` if it is a tick the record does not hold yet.

    Args:
        samples: The record, oldest first.
        sample: The driver's newest frame, or None before the first.
    """
    if sample is not None and (not samples or sample.tick > samples[-1].tick):
        samples.append(sample)


def nudged(pose: Sequence[float], index: int, step: float) -> list[float]:
    """Return ``pose`` with one coordinate moved by ``step``.

    The step goes up, or down when going up would leave [0, 1].

    Args:
        pose: 12 coordinates in [0, 1].
        index: Coordinate to move.
        step: Size of the move.

    Returns:
        The new pose.
    """
    target = list(pose)
    up = target[index] + step
    target[index] = up if up <= 1.0 else target[index] - step
    return target


def narrowed(config: ActuatorConfigMultiElementWing) -> list[int]:
    """Coordinates whose band is narrower than the whole range [0, 1].

    Args:
        config: The driver config.

    Returns:
        Their indices, in order.
    """
    return [
        i
        for i, (low, high) in enumerate(zip(config.coord_min, config.coord_max))
        if low > 0.0 or high < 1.0
    ]


def sweep_check_poses(
    start: Sequence[float], sweep: SweepSettings
) -> list[list[float]]:
    """Poses checked before the sweep: the safe pose, then one period.

    Args:
        start: The start pose.
        sweep: The sweep settings.

    Returns:
        ``check_samples + 1`` poses; the first is the safe pose.
    """
    times = [
        k * sweep.period_s / sweep.check_samples
        for k in range(sweep.check_samples)
    ]
    return [
        aoa_sine_pose(
            start,
            sweep.elements,
            sweep.center,
            sweep.amplitude,
            sweep.period_s,
            time_s,
        )
        for time_s in [0.0, *times]
    ]


@dataclass(frozen=True)
class TrackingStats:
    """How closely the applied pose followed the target during the sweep.

    Attributes:
        n_frames: Telemetry frames analysed.
        max_error: Largest ``|t_applied - t_target|`` in one frame.
        mean_error: Mean of that error over the frames.
        lag_ticks: Shift of the target, in ticks, that best explains the
            applied ``t``.
    """

    n_frames: int
    max_error: float
    mean_error: float
    lag_ticks: int


def tracking_stats(
    samples: Sequence[Telemetry], index: int, max_lag: int
) -> TrackingStats:
    """Compare the applied and the target coordinate ``index`` per frame.

    The lag is the shift ``k`` for which the target ``k`` ticks earlier
    matches the applied coordinate best (smallest mean difference); ticks
    missing from the record are left out.

    Args:
        samples: The recorded telemetry, oldest first.
        index: The coordinate, e.g. 2 for ``t1``.
        max_lag: Largest shift tried.

    Returns:
        The statistics.

    Raises:
        ValueError: If there are no samples.
    """
    if not samples:
        raise ValueError("No telemetry recorded.")
    errors = [abs(s.applied[index] - s.target[index]) for s in samples]
    by_tick = {s.tick: s for s in samples}
    best_lag, best_mean = 0, math.inf
    for lag in range(max_lag + 1):
        diffs = [
            abs(s.applied[index] - by_tick[s.tick - lag].target[index])
            for s in samples
            if s.tick - lag in by_tick
        ]
        if diffs and sum(diffs) / len(diffs) < best_mean - 1e-12:
            best_lag, best_mean = lag, sum(diffs) / len(diffs)
    return TrackingStats(
        n_frames=len(samples),
        max_error=max(errors),
        mean_error=sum(errors) / len(errors),
        lag_ticks=best_lag,
    )


def force_ranges(
    samples: Sequence[Telemetry], element: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Smallest and largest lift and drag of one element.

    Frames with an ADC error (NaN forces) are left out.

    Args:
        samples: The recorded telemetry.
        element: Element number, 1 to 4.

    Returns:
        ``((L_min, L_max), (D_min, D_max))``; NaN where no frame had a
        valid value.
    """
    lift = [s.forces[2 * (element - 1)] for s in samples]
    drag = [s.forces[2 * (element - 1) + 1] for s in samples]

    def _range(values: list[float]) -> tuple[float, float]:
        valid = [v for v in values if math.isfinite(v)]
        if not valid:
            return math.nan, math.nan
        return min(valid), max(valid)

    return _range(lift), _range(drag)


def count_flag(samples: Sequence[Telemetry], flag: Flag) -> int:
    """Number of frames with ``flag`` set.

    Args:
        samples: The recorded telemetry.
        flag: The flag to count.

    Returns:
        The count.
    """
    return sum(1 for s in samples if flag in s.flags)


# ─── Results ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one check.

    Attributes:
        name: Short name.
        status: ``PASS``, ``FAIL`` or ``SKIP``.
        detail: What was measured.
    """

    name: str
    status: str
    detail: str


def _result(name: str, ok: bool, detail: str) -> CheckResult:
    result = CheckResult(name, "PASS" if ok else "FAIL", detail)
    logger.info(f"{result.status} {name}: {detail}")
    return result


def _skip(name: str, why: str) -> CheckResult:
    logger.info(f"SKIP {name}: {why}")
    return CheckResult(name, "SKIP", why)


def _fmt(pose: Iterable[float]) -> str:
    return "[" + " ".join(f"{c:.3f}" for c in pose) + "]"


def _command(
    actuator: ActuatorMultiElementWing, pose: Sequence[float]
) -> dict[int, float]:
    """The command that sends ``pose`` through the driver's bands."""
    cfg = actuator.config
    return coords_to_command(pose, cfg.coord_min, cfg.coord_max)


# ─── Steps on the setup ─────────────────────────────────────────────────────


def watch(
    actuator: ActuatorMultiElementWing,
    seconds: float,
    samples: list[Telemetry],
) -> None:
    """Record every new telemetry frame for ``seconds``.

    Args:
        actuator: The connected driver.
        seconds: How long to watch.
        samples: The record to append to.
    """
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        record_new(samples, actuator.latest_telemetry())
        time.sleep(PACING_SLEEP_S)


def record_fresh(
    actuator: ActuatorMultiElementWing, seconds: float
) -> list[Telemetry]:
    """Record the frames that arrive during the next ``seconds``.

    The frame that is newest when recording starts is left out: right
    after a blocking ``MOVE_TO`` or ``TARE`` it is still the one from
    before the command.

    Args:
        actuator: The connected driver.
        seconds: How long to record.

    Returns:
        The new frames, oldest first.
    """
    before = actuator.latest_telemetry()
    samples: list[Telemetry] = [] if before is None else [before]
    watch(actuator, seconds, samples)
    return samples if before is None else samples[1:]


def first_frame(
    actuator: ActuatorMultiElementWing, timeout_s: float
) -> Telemetry:
    """Wait for the first telemetry frame after connecting.

    Args:
        actuator: The connected driver.
        timeout_s: Longest wait.

    Returns:
        The frame.

    Raises:
        TimeoutError: If none arrives within ``timeout_s``.
    """
    end = time.perf_counter() + timeout_s
    while time.perf_counter() < end:
        sample = actuator.latest_telemetry()
        if sample is not None:
            return sample
        time.sleep(PACING_SLEEP_S)
    raise TimeoutError(f"No telemetry within {timeout_s} s.")


def check_feedback(
    actuator: ActuatorMultiElementWing,
    config: ActuatorConfigMultiElementWing,
    bench: BenchSettings,
) -> CheckResult:
    """Record the telemetry and compare its tick rate with the period.

    Args:
        actuator: The connected driver.
        config: The driver's config.
        bench: The bench settings.

    Returns:
        The result.
    """
    samples: list[Telemetry] = []
    watch(actuator, bench.feedback_s, samples)
    if len(samples) < 2:
        return _result("feedback", False, f"{len(samples)} frame(s)")
    stats = stream_stats(samples)
    expected_hz = 1e6 / config.period_us
    ok = abs(stats.tick_rate_hz / expected_hz - 1.0) <= bench.rate_tolerance
    feedback = actuator.get_feedback()
    (l_min, l_max), (d_min, d_max) = force_ranges(samples, 1)
    logger.info(f"pose {_fmt(feedback[:N_COORDS])}")
    logger.info(
        f"element 1: L in [{l_min:.4g}, {l_max:.4g}], "
        f"D in [{d_min:.4g}, {d_max:.4g}] (firmware units)"
    )
    return _result(
        "feedback",
        ok,
        f"{stats.n_frames} frames, {stats.tick_rate_hz:.2f} Hz, "
        f"{stats.lost_frames} tick(s) missing from the record",
    )


def check_targets(
    actuator: ActuatorMultiElementWing,
    start: Sequence[float],
    bench: BenchSettings,
) -> list[CheckResult]:
    """Ask the firmware about the feasible and the infeasible target.

    Args:
        actuator: The connected driver.
        start: The start pose.
        bench: The bench settings.

    Returns:
        One result per target.
    """
    feasible = actuator.check_target(
        nudged(start, bench.nudge_index, bench.nudge_step)
    )
    infeasible = actuator.check_target(bench.infeasible_pose)
    return [
        _result(
            "check_feasible",
            feasible.status == Status.OK,
            f"{feasible.status.name} (detail {feasible.detail})",
        ),
        _result(
            "check_infeasible",
            infeasible.status in REFUSED,
            f"{infeasible.status.name} (detail {infeasible.detail})",
        ),
    ]


@dataclass(frozen=True)
class MoveResult:
    """Outcome of one ``MOVE_TO``.

    Attributes:
        ok: Answered ``OK``.
        detail: What happened, for the report.
    """

    ok: bool
    detail: str


def timed_move_to(
    actuator: ActuatorMultiElementWing, pose: Sequence[float]
) -> MoveResult:
    """Move with a blocking ``MOVE_TO`` and time it.

    Args:
        actuator: The connected driver.
        pose: The goal.

    Returns:
        Whether it was answered ``OK``, with status, detail and duration.
    """
    started = time.perf_counter()
    actuator.apply(_command(actuator, pose), wait=True)
    duration = time.perf_counter() - started
    ack = actuator.last_ack
    if ack is None:
        return MoveResult(False, "no ACK")
    note = ", no hysteresis compensation" if ack.detail == 1 else ""
    return MoveResult(
        ack.status == Status.OK,
        f"{ack.status.name} (detail {ack.detail}{note}) in {duration:.2f} s",
    )


def wait_reached(
    actuator: ActuatorMultiElementWing,
    target: Sequence[float],
    bench: BenchSettings,
) -> tuple[bool, float]:
    """Wait until the applied pose is at ``target`` and has stopped.

    Args:
        actuator: The connected driver.
        target: The pose to reach.
        bench: The bench settings.

    Returns:
        Whether it was reached in time, and the remaining largest
        coordinate difference.
    """
    end = time.perf_counter() + bench.reach_timeout_s
    diff = math.inf
    while time.perf_counter() < end:
        sample = actuator.latest_telemetry()
        if sample is not None:
            diff = max(abs(a - t) for a, t in zip(sample.applied, target))
            if (
                diff <= bench.reach_tolerance
                and Flag.MOVING not in sample.flags
            ):
                return True, diff
        time.sleep(PACING_SLEEP_S)
    return False, diff


def run_single_moves(
    actuator: ActuatorMultiElementWing,
    start: Sequence[float],
    bench: BenchSettings,
) -> list[CheckResult]:
    """Feasible target, infeasible target, then MOVE_TO back to the start.

    Args:
        actuator: The connected driver.
        start: The start pose.
        bench: The bench settings.

    Returns:
        One result per move.
    """
    target = nudged(start, bench.nudge_index, bench.nudge_step)
    actuator.apply(_command(actuator, target))
    reached, diff = wait_reached(actuator, target, bench)
    results = [
        _result(
            "feasible",
            reached and not actuator.target_refused,
            f"target {_fmt(target)}, largest difference {diff:.4f}",
        )
    ]

    before = actuator.latest_telemetry()
    actuator.apply(_command(actuator, bench.infeasible_pose))
    refused = actuator.target_refused
    samples: list[Telemetry] = []
    watch(actuator, bench.settle_s, samples)
    moved = before is not None and any(
        max(abs(a - b) for a, b in zip(s.applied, before.applied))
        > bench.reach_tolerance
        for s in samples
    )
    ack = actuator.last_ack
    status = ack.status.name if ack is not None else "no ACK"
    results.append(
        _result(
            "infeasible",
            refused and not moved,
            f"{status}, setup {'moved' if moved else 'stayed put'}",
        )
    )

    back = timed_move_to(actuator, start)
    results.append(_result("move_back", back.ok, back.detail))
    return results


def check_sweep_poses(
    actuator: ActuatorMultiElementWing,
    start: Sequence[float],
    sweep: SweepSettings,
) -> CheckResult:
    """Check the safe pose and one sampled period with ``check_target``.

    Args:
        actuator: The connected driver.
        start: The start pose.
        sweep: The sweep settings.

    Returns:
        PASS if the firmware accepts every pose.
    """
    poses = sweep_check_poses(start, sweep)
    index = 3 * (sweep.elements[0] - 1) + 2
    t_values = [pose[index] for pose in poses]
    logger.info(
        f"sweep: elements {list(sweep.elements)}, t in "
        f"[{min(t_values):.3f}, {max(t_values):.3f}], period "
        f"{sweep.period_s} s, {sweep.cycles} cycle(s)"
    )
    for k, pose in enumerate(poses):
        ack = actuator.check_target(pose)
        if ack.status != Status.OK:
            name = "safe pose" if k == 0 else f"sine pose {k}"
            return _result(
                "sweep_check",
                False,
                f"{name} {_fmt(pose)}: {ack.status.name} "
                f"(detail {ack.detail})",
            )
    return _result("sweep_check", True, f"{len(poses)} poses OK")


def run_sweep(
    actuator: ActuatorMultiElementWing,
    config: ActuatorConfigMultiElementWing,
    start: Sequence[float],
    sweep: SweepSettings,
) -> list[CheckResult]:
    """MOVE_TO the safe pose, stream the sine, MOVE_TO back.

    Args:
        actuator: The connected driver.
        config: The driver's config.
        start: The start pose.
        sweep: The sweep settings.

    Returns:
        Results for both moves, the stream and the tracking.
    """
    safe = sweep_check_poses(start, sweep)[0]
    to_safe = timed_move_to(actuator, safe)
    results = [_result("move_to_safe", to_safe.ok, to_safe.detail)]
    if not to_safe.ok:
        return results

    tick_s = config.period_us / 1e6
    n_ticks = round(sweep.cycles * sweep.period_s / tick_s)
    resends_before = actuator.resends
    samples: list[Telemetry] = []
    n_ok = n_refused = 0
    pace = PacedLoop(rate_hz=1.0 / tick_s)
    try:
        k = 0
        while k < n_ticks:
            record_new(samples, actuator.latest_telemetry())
            if not pace.ready():
                continue
            k += 1
            pose = aoa_sine_pose(
                start,
                sweep.elements,
                sweep.center,
                sweep.amplitude,
                sweep.period_s,
                k * tick_s,
            )
            actuator.apply(_command(actuator, pose))
            if actuator.target_refused:
                n_refused += 1
            else:
                n_ok += 1
        watch(actuator, sweep.trailing_ticks * tick_s, samples)
    finally:
        back = timed_move_to(actuator, start)

    resends = actuator.resends - resends_before
    results.append(
        _result(
            "sweep_stream",
            n_ok == n_ticks,
            f"{n_ticks} SET_TARGET sent: {n_ok} OK, {n_refused} refused, "
            f"{resends} resent",
        )
    )
    results.extend(_sweep_report(samples, sweep))
    results.append(_result("move_back_after_sweep", back.ok, back.detail))
    return results


def _sweep_report(
    samples: Sequence[Telemetry], sweep: SweepSettings
) -> list[CheckResult]:
    """Tracking, flags and forces of the recorded sweep."""
    if len(samples) < 2:
        return [_result("sweep_tracking", False, "no telemetry recorded")]
    element = sweep.elements[0]
    stats = tracking_stats(samples, 3 * (element - 1) + 2, sweep.max_lag_ticks)
    missing = stream_stats(samples).lost_frames
    blocked = count_flag(samples, Flag.PATH_BLOCKED)
    watchdog = count_flag(samples, Flag.WATCHDOG)
    (l_min, l_max), (d_min, d_max) = force_ranges(samples, element)
    logger.info(
        f"element {element}: L in [{l_min:.4g}, {l_max:.4g}], "
        f"D in [{d_min:.4g}, {d_max:.4g}] (firmware units)"
    )
    if stats.max_error > sweep.max_tracking_error:
        logger.info(
            "The applied t trails the target: the period is short for "
            "max_step_deg. Try a longer --aoa-period."
        )
    return [
        _result(
            "sweep_tracking",
            stats.max_error <= sweep.max_tracking_error,
            f"|t_applied - t_target| max {stats.max_error:.4f}, mean "
            f"{stats.mean_error:.4f}, lag {stats.lag_ticks} tick(s), "
            f"{stats.n_frames} frames, {missing} tick(s) missing from the "
            "recording (it pauses while a lost reply is resent)",
        ),
        _result(
            "sweep_flags",
            blocked == 0 and watchdog == 0,
            f"PATH_BLOCKED in {blocked} frame(s), WATCHDOG in "
            f"{watchdog} frame(s)",
        ),
    ]


def run_bands(
    config: ActuatorConfigMultiElementWing, bench: BenchSettings
) -> list[CheckResult]:
    """Connect with home and tare, visit every band end, move home.

    Each band end is the home pose with one coordinate at ``coord_min``
    or ``coord_max``. It is checked with ``check_target`` first, and only
    if the firmware accepts it sent as the home command with that
    coordinate at -1 or 1.

    Args:
        config: The driver config with home pose, bands and tare.
        bench: The bench settings (reach timeout and tolerance).

    Returns:
        The home check, one result per band end, and the move home.
    """
    assert config.home_pose is not None, "run_bands needs a home pose"
    home = list(config.home_pose)
    results: list[CheckResult] = []
    with ActuatorMultiElementWing(config) as actuator:
        first_frame(actuator, bench.first_frame_timeout_s)
        reached, diff = wait_reached(actuator, home, bench)
        samples = record_fresh(actuator, bench.settle_s)
        forces = [force_ranges(samples, element) for element in (1, 2)]
        logger.info(
            "after the tare: "
            + ", ".join(
                f"element {element}: L in [{lift[0]:.4g}, {lift[1]:.4g}], "
                f"D in [{drag[0]:.4g}, {drag[1]:.4g}]"
                for element, (lift, drag) in zip((1, 2), forces)
            )
            + " (firmware units)"
        )
        tared = "tared" if config.tare_on_start else "not tared"
        results.append(
            _result(
                "home_tare",
                reached,
                f"home {_fmt(home)}, largest difference {diff:.4f}, {tared}",
            )
        )
        for i in narrowed(config):
            ends = ((-1.0, "min", config.coord_min[i]),)
            ends += ((1.0, "max", config.coord_max[i]),)
            for value, side, coord in ends:
                name = f"band_{FEEDBACK_NAMES[i]}_{side}"
                pose = list(home)
                pose[i] = coord
                ack = actuator.check_target(pose)
                if ack.status != Status.OK:
                    results.append(
                        _result(
                            name,
                            False,
                            f"{_fmt(pose)}: {ack.status.name} "
                            f"(detail {ack.detail})",
                        )
                    )
                    continue
                actuator.apply({**_command(actuator, home), i: value})
                reached, diff = wait_reached(actuator, pose, bench)
                results.append(
                    _result(
                        name,
                        reached and not actuator.target_refused,
                        f"command {value:+.0f} -> {FEEDBACK_NAMES[i]} = "
                        f"{coord:.3f}, largest difference {diff:.4f}",
                    )
                )
        back = timed_move_to(actuator, home)
        results.append(_result("move_home", back.ok, back.detail))
    return results


# ─── Main ───────────────────────────────────────────────────────────────────


def run(
    config: ActuatorConfigMultiElementWing,
    bench: BenchSettings,
    sweep: SweepSettings,
    bands: BandSettings,
    *,
    motion: bool,
) -> list[CheckResult]:
    """Connect, run every block, and hold the setup when done.

    Args:
        config: The driver's config.
        bench: The bench settings.
        sweep: The sweep settings.
        bands: The settings of block 6.
        motion: Run the blocks that move the setup (after confirmation).

    Returns:
        Every result, in order.
    """
    results: list[CheckResult] = []
    with ActuatorMultiElementWing(config) as actuator:
        results.append(
            _result("connect", True, f"HELLO and START_STREAM on {config.port}")
        )
        start = list(first_frame(actuator, bench.first_frame_timeout_s).applied)
        logger.info(f"start pose {_fmt(start)}")
        results.append(check_feedback(actuator, config, bench))
        results.extend(check_targets(actuator, start, bench))

        if not motion:
            results.append(_skip("single_moves", "--no-motion"))
        elif ask_yes_no(
            "Move the setup: feasible target, infeasible target, MOVE_TO "
            "back to the start pose?"
        ):
            results.extend(run_single_moves(actuator, start, bench))
        else:
            results.append(_skip("single_moves", "not confirmed"))

        swept = check_sweep_poses(actuator, start, sweep)
        results.append(swept)
        if not motion:
            results.append(_skip("sweep", "--no-motion"))
        elif swept.status != "PASS":
            results.append(_skip("sweep", "a sweep pose is refused"))
        elif ask_yes_no(
            "Move the setup: MOVE_TO the safe pose, stream the sine, "
            "MOVE_TO back?"
        ):
            results.extend(run_sweep(actuator, config, start, sweep))
        else:
            results.append(_skip("sweep", "not confirmed"))

    if not motion:
        results.append(_skip("bands", "--no-motion"))
    elif ask_yes_no(
        "Connect again: move to the home pose, tare the load cells (the "
        "flow must be off), then send every narrowed coordinate to both "
        "band ends?"
    ):
        results.extend(run_bands(band_config(config, bands), bench))
    else:
        results.append(_skip("bands", "not confirmed"))
    return results


def main() -> None:
    """Parse arguments, run the bench blocks and print the summary."""
    parser = argparse.ArgumentParser(
        description="Bench run of the multielementwing actuator driver."
    )
    parser.add_argument("--config", help="Base YAML (default: configs/).")
    parser.add_argument("--port", help="The Teensy's data port.")
    parser.add_argument(
        "--no-motion",
        action="store_true",
        help="Run only the blocks that leave the setup where it is.",
    )
    parser.add_argument(
        "--aoa-elements",
        type=parse_elements,
        help="Elements to sweep, e.g. 1 or 1,3.",
    )
    parser.add_argument("--aoa-center", type=float, help="Mean t.")
    parser.add_argument("--aoa-amplitude", type=float, help="Peak deviation.")
    parser.add_argument("--aoa-period", type=float, help="Period in s.")
    parser.add_argument("--aoa-cycles", type=int, help="Periods streamed.")
    args = parser.parse_args()

    attach_console()
    try:
        loaded = load_local_config("multielementwing", path=args.config)
        actuator = actuator_values(loaded)
        if args.port:
            actuator["port"] = args.port
        if not actuator.get("port"):
            parser.error(
                "no port: pass --port or set multielementwing.port in "
                "local.yaml"
            )
        config = ActuatorConfigMultiElementWing(**actuator)
        bench = bench_settings(loaded["bench"])
        sweep = sweep_settings(loaded["aoa"], args)
        bands = band_settings(loaded["bands"])
        results = run(config, bench, sweep, bands, motion=not args.no_motion)
        logger.info("=== Summary ===")
        for r in results:
            logger.info(f"{r.status:4} {r.name:22} {r.detail}")
        if any(r.status == "FAIL" for r in results):
            raise SystemExit(1)
    except KeyboardInterrupt:
        logger.warning(
            "Interrupted: the setup was held and the stream stopped."
        )
        raise SystemExit(130) from None
    except (
        serial.SerialException,
        ConnectionError,
        TimeoutError,
        RuntimeError,
    ) as e:
        logger.error(f"Bench run stopped: {e}")
        raise SystemExit(1) from e
    finally:
        gg.finish()


if __name__ == "__main__":
    main()

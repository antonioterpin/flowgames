"""Tests for the multielementwing actuator bench script, no hardware.

The helpers are checked with hand-built telemetry. ``run`` then goes
through every block against the fake Teensy, which a background thread
ticks, with the operator's answers replaced by a fixed reply.
"""

import argparse
import math
import struct
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import goggles as gg
import pytest

from flowgames.actuation.hw.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.actuation.hw.multielementwing.protocol import (
    N_COORDS,
    Flag,
    MsgType,
    Status,
    Telemetry,
)
from tests.hw_diagnostics import _harness
from tests.hw_diagnostics._harness import load_local_config
from tests.hw_diagnostics.multielementwing import actuator_bench
from tests.hw_diagnostics.multielementwing import (
    protocol_bringup as bringup,
)
from tests.hw_diagnostics.multielementwing.actuator_bench import (
    band_config,
    band_settings,
    bench_settings,
    force_ranges,
    narrowed,
    nudged,
    parse_elements,
    record_new,
    run,
    run_bands,
    sweep_check_poses,
    sweep_settings,
    tracking_stats,
)
from tests.support.fake_teensy import FakeTeensy, patch_teensy

START = [0.5] * N_COORDS
NO_OPTIONS = argparse.Namespace(
    aoa_elements=None,
    aoa_center=None,
    aoa_amplitude=None,
    aoa_period=None,
    aoa_cycles=None,
)
LOCAL_EXAMPLE = Path(__file__).resolve().parents[3] / "local.yaml.example"
LOADED = load_local_config("multielementwing")
# The committed settings, shortened so a whole run takes about a second.
BENCH = replace(bench_settings(LOADED["bench"]), feedback_s=0.2, settle_s=0.05)
SWEEP = replace(
    sweep_settings(LOADED["aoa"], NO_OPTIONS),
    period_s=0.4,
    cycles=1,
    check_samples=8,
)
BANDS = band_settings(LOADED["bands"])


def _frame(
    tick: int,
    applied_t: float,
    target_t: float,
    forces: tuple[float, ...] = (0.0,) * 8,
    flags: Flag = Flag.STREAMING,
) -> Telemetry:
    """A telemetry frame where only t1 (index 2) matters."""
    applied = [0.5] * N_COORDS
    target = [0.5] * N_COORDS
    applied[2], target[2] = applied_t, target_t
    return Telemetry(
        t_us=tick * 20_000,
        tick=tick,
        flags=flags,
        last_cmd_seq=0,
        last_status=Status.OK,
        last_detail=0xFF,
        rejected=0,
        applied=tuple(applied),
        target=tuple(target),
        forces=forces,
    )


# ─── Helpers ────────────────────────────────────────────────────────────────


def test_record_new_keeps_each_tick_once() -> None:
    """The same frame twice, or no frame yet, adds nothing."""
    samples: list[Telemetry] = []
    record_new(samples, None)
    record_new(samples, _frame(0, 0.3, 0.3))
    record_new(samples, _frame(0, 0.3, 0.3))
    record_new(samples, _frame(1, 0.3, 0.3))
    assert [s.tick for s in samples] == [0, 1], "One entry per tick"


def test_nudged_stays_in_range() -> None:
    """The feasible target moves up, or down near the top of the range."""
    assert nudged(START, 1, 0.05)[1] == pytest.approx(0.55), "Up by default"
    top = [1.0] * N_COORDS
    assert nudged(top, 1, 0.05)[1] == pytest.approx(
        0.95
    ), "At the top the step goes down"


def test_sweep_check_poses_start_with_the_safe_pose() -> None:
    """The first pose is the safe pose; then one sampled period follows."""
    poses = sweep_check_poses(START, SWEEP)
    assert len(poses) == SWEEP.check_samples + 1, "Safe pose plus samples"
    assert poses[0][2] == pytest.approx(
        SWEEP.center
    ), "The safe pose has t = center"
    assert max(p[2] for p in poses) == pytest.approx(
        SWEEP.center + SWEEP.amplitude
    ), "The samples reach the top of the sine"


def test_tracking_stats_error_and_lag() -> None:
    """Error per frame and the lag of the applied t behind the target."""
    targets = [0.3 + 0.01 * k for k in range(20)]
    samples = [
        _frame(k, targets[k - 2] if k >= 2 else targets[0], targets[k])
        for k in range(20)
    ]
    stats = tracking_stats(samples, 2, SWEEP.max_lag_ticks)
    assert stats.lag_ticks == 2, "The applied t trails by two ticks"
    assert stats.max_error == pytest.approx(0.02), "Two ticks of 0.01 each"


def test_tracking_stats_skips_missing_ticks() -> None:
    """Ticks missing from the record are left out of the comparison."""
    samples = [_frame(k, 0.3, 0.3) for k in (0, 1, 3, 4)]
    stats = tracking_stats(samples, 2, SWEEP.max_lag_ticks)
    assert (stats.max_error, stats.lag_ticks) == (
        0.0,
        0,
    ), "A perfect follow has no error and no lag"


def test_force_ranges_ignore_nan() -> None:
    """Frames with an ADC error (NaN forces) do not count."""
    nan = (math.nan,) * 8
    samples = [
        _frame(0, 0.3, 0.3, forces=(1.0, -2.0, *(0.0,) * 6)),
        _frame(1, 0.3, 0.3, forces=nan, flags=Flag.ADC_ERROR),
        _frame(2, 0.3, 0.3, forces=(3.0, -1.0, *(0.0,) * 6)),
    ]
    assert force_ranges(samples, 1) == (
        (1.0, 3.0),
        (-2.0, -1.0),
    ), "L1 and D1 ranges over the valid frames"
    (l_min, _), _ = force_ranges(samples[1:2], 1)
    assert math.isnan(l_min), "No valid frame gives NaN"


@pytest.mark.parametrize("text", ["0", "5", "1,x", ""])
def test_parse_elements_rejects_bad_input(text: str) -> None:
    """Only element numbers 1 to 4 are accepted."""
    with pytest.raises(argparse.ArgumentTypeError, match="element"):
        parse_elements(text)


def test_settings_come_from_the_committed_yaml() -> None:
    """Every bench and sweep value is set in configs/multielementwing.yaml."""
    bench = bench_settings(LOADED["bench"])
    sweep = sweep_settings(LOADED["aoa"], NO_OPTIONS)
    assert bench.first_frame_timeout_s > 0, "The first frame needs a wait"
    assert (sweep.elements, sweep.center, sweep.amplitude) == (
        (1,),
        0.3,
        0.1,
    ), "The default sweep is element 1 at t = 0.3 +- 0.1"
    assert sweep.max_lag_ticks > 0, "The lag search needs a range"
    assert sweep.trailing_ticks > 0, "The last frames must be recorded"


class _FrameSource:
    """Hands out one frame per call, then repeats the last one."""

    def __init__(self, frames: list[Telemetry]) -> None:
        self.frames = frames
        self.calls = 0

    def latest_telemetry(self) -> Telemetry:
        frame = self.frames[min(self.calls, len(self.frames) - 1)]
        self.calls += 1
        return frame


def test_record_fresh_leaves_out_the_frame_from_before() -> None:
    """The frame that was newest when recording starts is not recorded."""
    stale = _frame(5, 0.3, 0.3, forces=(-18.0,) * 8)
    fresh = [_frame(tick, 0.3, 0.3) for tick in (6, 7, 8)]
    source = _FrameSource([stale, stale, *fresh])
    samples = actuator_bench.record_fresh(
        source, 0.05  # type: ignore[arg-type]
    )
    assert [s.tick for s in samples] == [
        6,
        7,
        8,
    ], "Only frames that arrive after the start may be recorded"
    lift, _ = force_ranges(samples, 1)
    assert lift == (0.0, 0.0), "The untared frame must not reach the ranges"


def test_band_settings_build_a_valid_driver_config() -> None:
    """The bands section of the YAML gives a driver config that loads."""
    config = band_config(_config(), BANDS)
    assert config.home_pose == tuple(
        BANDS.home_pose
    ), "The driver must move to the bench's home pose"
    assert config.tare_on_start, "The bands block tares at the home pose"
    assert narrowed(config), "The committed bands must narrow a coordinate"


def test_narrowed_lists_the_coordinates_with_a_narrower_band() -> None:
    """Only coordinates whose band is narrower than [0, 1] are listed."""
    coord_min = [0.0] * N_COORDS
    coord_max = [1.0] * N_COORDS
    coord_min[2], coord_max[7] = 0.2, 0.4
    config = _config(coord_min=coord_min, coord_max=coord_max)
    assert narrowed(config) == [2, 7], "Coordinates 2 and 7 are narrowed"


def test_command_line_overrides_the_yaml() -> None:
    """An --aoa option replaces the YAML value; unset options keep it."""
    section = {
        "elements": [1],
        "center": 0.3,
        "amplitude": 0.1,
        "period_s": 4.0,
        "cycles": 2,
        "check_samples": 24,
        "max_tracking_error": 0.02,
        "max_lag_ticks": 10,
        "trailing_ticks": 3,
    }
    args = argparse.Namespace(
        aoa_elements=(1, 3),
        aoa_center=None,
        aoa_amplitude=None,
        aoa_period=8.0,
        aoa_cycles=None,
    )
    sweep = sweep_settings(section, args)
    assert (sweep.elements, sweep.period_s, sweep.center) == (
        (1, 3),
        8.0,
        0.3,
    ), "Options set on the command line win, the rest comes from YAML"


# ─── run() against the fake Teensy ──────────────────────────────────────────


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeTeensy]:
    """A fake Teensy ticked every 2 ms by a background thread."""
    teensy = patch_teensy(
        monkeypatch,
        FakeTeensy(
            initial_pose=START,
            infeasible=lambda coords: min(coords) > 0.99,
        ),
    )
    stop = threading.Event()
    tick_s = _config().period_us / 1e6

    def _tick() -> None:
        while not stop.wait(tick_s):
            if teensy.is_open:
                teensy.tick()

    thread = threading.Thread(target=_tick, daemon=True)
    thread.start()
    yield teensy
    stop.set()
    thread.join(timeout=1.0)


@pytest.fixture
def answer(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    """Set the operator's answer to every y/N question."""

    def _set(reply: bool) -> None:
        monkeypatch.setattr(actuator_bench, "ask_yes_no", lambda _q: reply)

    return _set


def _config(**overrides: Any) -> ActuatorConfigMultiElementWing:
    return ActuatorConfigMultiElementWing(port="fake-port", **overrides)


def _statuses(results: list[actuator_bench.CheckResult]) -> dict[str, str]:
    return {r.name: r.status for r in results}


def _moving(fake: FakeTeensy) -> list[int]:
    moving = (MsgType.SET_TARGET, MsgType.MOVE_TO)
    return [f.msg_type for f in fake.received if f.msg_type in moving]


def test_full_run_passes_on_the_fake(
    fake: FakeTeensy, answer: Callable[[bool], None]
) -> None:
    """Every block passes, and the setup ends at the start pose."""
    answer(True)
    results = run(_config(), BENCH, SWEEP, BANDS, motion=True)
    failed = [r for r in results if r.status != "PASS"]
    assert not failed, f"Every block must pass on the fake: {failed}"
    assert [r.name for r in results][-1] == (
        "move_home"
    ), "The run ends with the MOVE_TO home of the bands block"
    assert fake.applied == pytest.approx(
        BANDS.home_pose, abs=1e-6
    ), "The setup must end at the home pose"
    assert not fake.streaming, "The stream must be stopped at the end"


def test_no_motion_moves_nothing(
    fake: FakeTeensy, answer: Callable[[bool], None]
) -> None:
    """--no-motion skips both moving blocks and sends no target."""
    answer(True)
    statuses = _statuses(run(_config(), BENCH, SWEEP, BANDS, motion=False))
    assert (statuses["single_moves"], statuses["sweep"]) == (
        "SKIP",
        "SKIP",
    ), "Both moving blocks must be skipped"
    assert statuses["sweep_check"] == "PASS", "The checks still run"
    assert statuses["bands"] == "SKIP", "The bands block moves the setup"
    assert not _moving(fake), "No SET_TARGET or MOVE_TO may be sent"


def test_declined_question_moves_nothing(
    fake: FakeTeensy, answer: Callable[[bool], None]
) -> None:
    """Answering no to both questions leaves the setup where it is."""
    answer(False)
    statuses = _statuses(run(_config(), BENCH, SWEEP, BANDS, motion=True))
    assert statuses["sweep"] == "SKIP", "A declined sweep is skipped"
    assert not _moving(fake), "No SET_TARGET or MOVE_TO may be sent"


def test_refused_sweep_pose_stops_before_moving(
    fake: FakeTeensy, answer: Callable[[bool], None]
) -> None:
    """A sine pose the firmware refuses stops the sweep before any move."""
    answer(True)
    fake.infeasible = lambda coords: coords[2] > 0.35
    results = run(_config(), BENCH, SWEEP, BANDS, motion=False)
    statuses = _statuses(results)
    assert statuses["sweep_check"] == "FAIL", "The refused pose must fail"
    assert not _moving(fake), "Nothing may move"


def test_bands_block_reaches_every_band_end(fake: FakeTeensy) -> None:
    """Home, tare, then every narrowed coordinate at both band ends."""
    config = band_config(_config(), BANDS)
    results = run_bands(config, BENCH)
    failed = [r for r in results if r.status != "PASS"]
    assert not failed, f"Every band check must pass on the fake: {failed}"
    assert len(results) == 2 + 2 * len(
        narrowed(config)
    ), "One home check, two ends per narrowed coordinate, one move home"
    assert fake.received[2].msg_type == MsgType.MOVE_TO, "Home comes first"
    assert fake.received[3].msg_type == MsgType.TARE, "Then the tare"
    assert fake.applied == pytest.approx(
        BANDS.home_pose, abs=1e-6
    ), "The block must end at the home pose"


def test_refused_band_end_is_not_sent(fake: FakeTeensy) -> None:
    """A band end the firmware refuses fails without a SET_TARGET to it."""
    config = band_config(_config(), BANDS)
    index = narrowed(config)[0]
    high = config.coord_max[index]
    fake.infeasible = lambda coords: coords[index] > high - 1e-6
    statuses = _statuses(run_bands(config, BENCH))
    name = f"band_{actuator_bench.FEEDBACK_NAMES[index]}_max"
    assert statuses[name] == "FAIL", "A refused band end must fail"
    sent_high = [
        f
        for f in fake.received
        if f.msg_type == MsgType.SET_TARGET
        and abs(_target_coord(f.payload, index) - high) < 1e-6
    ]
    assert not sent_high, "A refused band end must not be sent"


def _target_coord(payload: bytes, index: int) -> float:
    """One coordinate of a SET_TARGET payload."""
    return struct.unpack_from("<f", payload, 4 * index)[0]


def test_the_bench_config_builds_the_driver_config_without_unknown_keys() -> (
    None
):
    """The top-level values build the driver config as the scripts do.

    The dataclass rejects an unknown key, so building it checks every key.
    """
    values = bringup.actuator_values(LOADED)

    config = ActuatorConfigMultiElementWing(**{**values, "port": "/dev/X"})

    assert (
        config.period_us == LOADED["period_us"]
    ), f"The driver must get the YAML's tick period, got {config.period_us}"
    assert not set(values) & {
        "bench",
        "aoa",
        "bringup",
        "bands",
    }, f"The test sections must stay out of the driver values: {sorted(values)}"


def test_the_example_local_yaml_sets_the_bench_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bench scripts take ``port`` from the flat example section."""
    example = dict(gg.load_configuration(str(LOCAL_EXAMPLE)))
    monkeypatch.setattr(_harness, "LOCAL_CONFIG_PATH", str(LOCAL_EXAMPLE))

    values = bringup.actuator_values(load_local_config("multielementwing"))

    assert (
        values.get("port") == example["multielementwing"]["port"]
    ), f"The bench scripts must get the example's port, got {values}"

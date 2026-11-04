"""Unit tests for :mod:`flowgames.utils`."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure
from tinyros import TinyNetworkConfig

from flowgames import utils
from flowgames.utils import (
    TimeoutError as FlowGamesTimeoutError,
)
from flowgames.utils import (
    advance_periodic_deadline,
    align_to_period_grid,
    figure_to_numpy,
    flag_to_bool,
    load_network_config,
    main_process_timestamp,
    read_process_memory,
    sleep_with_progress,
    synchronized,
    timeout,
    to_scalar,
)

# --------------------------------------------------------------------------
# advance_periodic_deadline
# --------------------------------------------------------------------------


def test_periodic_deadline_preserves_grid_when_work_finishes_on_time() -> None:
    """On-time work advances to the next point on the existing grid."""
    result = advance_periodic_deadline(
        deadline=0.1,
        period=0.1,
        completed_at=0.11,
    )

    assert result == pytest.approx(
        0.2
    ), "On-time work should retain the phase-locked periodic grid."


def test_periodic_deadline_reanchors_after_a_multi_period_stall() -> None:
    """Missed slots are dropped and recovery waits one complete period."""
    result = advance_periodic_deadline(
        deadline=0.1,
        period=0.1,
        completed_at=0.55,
    )

    assert result == pytest.approx(0.65), (
        "A stalled schedule should resume one period after completion, not "
        "replay old deadlines."
    )


def test_periodic_deadline_is_strictly_after_completion() -> None:
    """Completing exactly on the next slot drops it instead of running twice."""
    result = advance_periodic_deadline(
        deadline=0.1,
        period=0.1,
        completed_at=0.2,
    )

    assert result == pytest.approx(
        0.3
    ), "The next deadline must be strictly later than completion."


@pytest.mark.parametrize("period", [0.0, -0.1, float("inf"), float("nan")])
def test_periodic_deadline_rejects_non_positive_period(period: float) -> None:
    """Periodic deadline advancement requires a positive period."""
    with pytest.raises(ValueError, match="period must be > 0"):
        advance_periodic_deadline(
            deadline=0.1,
            period=period,
            completed_at=0.2,
        )


# --------------------------------------------------------------------------
# align_to_period_grid
# --------------------------------------------------------------------------


def test_period_zero_past_start_returns_unchanged() -> None:
    """A zero period has no grid: return start unchanged, never spin.

    This pins the zero-period spin fix: a naive
    ``while start < now: start += period`` loop would advance by 0 forever.
    """
    start = 100.0
    now = start + 10.0  # start is 10 s in the past

    result = align_to_period_grid(start_time=start, now=now, period=0.0)

    assert result == start, "Zero period must return start_time unchanged."


def test_negative_period_returns_unchanged() -> None:
    """A non-positive period has no grid and returns start unchanged."""
    start = 100.0
    now = start + 10.0

    result = align_to_period_grid(start_time=start, now=now, period=-1.0)

    assert result == start, "Negative period must return start_time unchanged."


def test_past_start_returns_first_grid_point_on_grid() -> None:
    """A past start with period > 0 snaps to the first grid point >= now."""
    start = 100.0
    now = 105.3
    period = 1.0

    result = align_to_period_grid(start_time=start, now=now, period=period)

    # Grid is anchored at start_time, so 106.0 is the first point >= 105.3.
    assert result == pytest.approx(106.0), "Should land on the anchored grid."
    assert result >= now, "Returned point must be at or after now."
    assert result - period < now, "Must be the *first* grid point >= now."

    # It lies exactly on the grid anchored at start_time.
    steps = (result - start) / period
    assert steps == pytest.approx(round(steps)), "Result must sit on the grid."


def test_start_already_on_now_boundary_returns_unchanged() -> None:
    """When start == now there is nothing to advance past."""
    start = 100.0

    result = align_to_period_grid(start_time=start, now=start, period=1.0)

    assert result == start, "start == now must return start unchanged."


def test_future_start_returned_unchanged() -> None:
    """A start already in the future is left untouched."""
    start = 200.0
    now = 100.0

    result = align_to_period_grid(start_time=start, now=now, period=1.0)

    assert result == start, "A future start_time must be returned unchanged."


def test_huge_gap_tiny_period_lands_exactly_on_grid() -> None:
    """A huge past gap with a tiny period lands exactly on the grid.

    A naive catch-up loop would need ~2**41 float additions here, so the
    test completing at all demonstrates the closed form; the assertion
    checks the distinguishing property -- exact grid alignment. ``now``
    is chosen exactly representable and on the grid so no float slack is
    needed.
    """
    start = 0.0
    period = 0.5
    now = float(2**40)  # ~1.1e12, exactly representable and a grid multiple

    result = align_to_period_grid(start_time=start, now=now, period=period)

    assert (
        result == now
    ), "now is on the grid, so the first point >= now is now."


def test_huge_gap_offset_now_stays_within_one_period() -> None:
    """With now off the grid, result is the first grid point within a period."""
    start = 0.0
    period = 1e-3
    now = 1e9 + 0.3  # ~1e12 periods in the past, off the grid

    result = align_to_period_grid(start_time=start, now=now, period=period)

    # First grid point >= now: within one period above now (tight tolerance for
    # the large magnitudes involved).
    tol = period + 1e-6
    assert (
        result >= now - 1e-6
    ), "Result must be at (within float slack) or after now."
    assert result - now < tol, "Result must be the first grid point above now."


# --------------------------------------------------------------------------
# flag_to_bool
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(True, True, id="bool"),
        pytest.param(0, False, id="int"),
        pytest.param(2, True, id="nonzero-int"),
        pytest.param([True], True, id="single-list"),
        pytest.param((False,), False, id="single-tuple"),
        pytest.param(np.array(True), True, id="zero-d-array"),
        pytest.param(np.array([False]), False, id="one-element-array"),
        pytest.param(np.bool_(True), True, id="numpy-scalar"),
    ],
)
def test_flag_to_bool_unwraps_every_accepted_shape(
    value: Any, expected: bool
) -> None:
    """Flags survive the wrappers inter-process transport adds.

    A flag may arrive bare or wrapped in a one-element list, tuple or
    array; every form must collapse to the same Python bool.
    """
    result = flag_to_bool(value)

    assert (
        result is expected
    ), f"flag_to_bool({value!r}) must return {expected}, got {result!r}"
    assert isinstance(result, bool), "The result must be a plain bool"


@pytest.mark.parametrize(
    "value",
    [
        pytest.param([], id="empty-list"),
        pytest.param([True, False], id="two-element-list"),
        pytest.param((1, 2, 3), id="three-element-tuple"),
    ],
)
def test_flag_to_bool_rejects_non_single_element_sequences(
    value: list[Any] | tuple[Any, ...],
) -> None:
    """A list/tuple that is not exactly one element is ambiguous."""
    with pytest.raises(ValueError, match="single-element list/tuple"):
        flag_to_bool(value)


# --------------------------------------------------------------------------
# to_scalar
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(1.5, 1.5, id="float"),
        pytest.param(2, 2.0, id="int"),
        pytest.param([3.5], 3.5, id="single-list"),
        pytest.param((4.5,), 4.5, id="single-tuple"),
        pytest.param(np.float32(5.5), 5.5, id="numpy-scalar"),
        pytest.param(np.array(6.5), 6.5, id="zero-d-array"),
        pytest.param(np.array([7.5]), 7.5, id="one-element-array"),
    ],
)
def test_to_scalar_normalizes_every_accepted_shape(
    value: Any, expected: float
) -> None:
    """Measurements collapse to a float whatever container they arrive in."""
    result = to_scalar(value)

    assert result == pytest.approx(
        expected
    ), f"Every accepted container must collapse to the same float, got {result}"
    assert isinstance(result, float), "The result must be a plain float"


@pytest.mark.parametrize(
    "value",
    [
        pytest.param([], id="empty-list"),
        pytest.param([1.0, 2.0], id="two-element-list"),
    ],
)
def test_to_scalar_rejects_non_single_element_sequences(
    value: list[Any],
) -> None:
    """A list that is not exactly one element has no single scalar value."""
    with pytest.raises(ValueError, match="single-element list/tuple"):
        to_scalar(value)


def test_to_scalar_falls_back_to_float_when_not_array_convertible() -> None:
    """A value numpy cannot ingest still converts through ``float``.

    Some payloads expose ``__float__`` without being array-like; the
    ``np.asarray`` attempt raises for those and the fallback carries the
    conversion.
    """

    class NotArrayLike:
        """A float-convertible value that refuses array conversion."""

        def __array__(self, *args: Any, **kwargs: Any) -> np.ndarray:
            """Refuse to be converted to an array."""
            raise TypeError("not array convertible")

        def __float__(self) -> float:
            """Convert to the underlying float."""
            return 8.5

    assert to_scalar(NotArrayLike()) == pytest.approx(8.5), (
        "A value numpy cannot ingest must still convert through float, got"
        f" {to_scalar(NotArrayLike())}"
    )


# --------------------------------------------------------------------------
# synchronized
# --------------------------------------------------------------------------


class _Guarded:
    """Instance whose synchronized methods track observed concurrency.

    ``_synchronization_lock`` is declared but never assigned here: the
    decorator installs it on first call, which is what the laziness test
    below observes.
    """

    _synchronization_lock: Any

    def __init__(self) -> None:
        """Start with no in-flight calls."""
        self.active = 0
        self.max_concurrent = 0
        self.calls = 0

    @synchronized
    def work(self) -> int:
        """Hold the lock briefly, recording peak concurrency."""
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        time.sleep(0.01)
        self.active -= 1
        self.calls += 1
        return self.calls

    @synchronized
    def outer(self) -> int:
        """Call another synchronized method while already holding the lock."""
        return self.work()


def test_synchronized_creates_the_lock_lazily_and_reuses_it() -> None:
    """The per-instance lock appears on first call and is then kept."""
    guarded = _Guarded()
    assert not hasattr(
        guarded, "_synchronization_lock"
    ), "The lock must not exist before the first synchronized call"

    guarded.work()
    lock = guarded._synchronization_lock
    guarded.work()

    assert (
        guarded._synchronization_lock is lock
    ), "The lock must be created once and reused, not rebuilt per call"


def test_synchronized_locks_are_per_instance() -> None:
    """Two instances hold independent locks, so they never block each other."""
    first, second = _Guarded(), _Guarded()
    first.work()
    second.work()

    assert first._synchronization_lock is not second._synchronization_lock, (
        "Each instance must hold its own lock, or two objects would block each"
        " other."
    )


def test_synchronized_is_reentrant() -> None:
    """A synchronized method may call another one on the same instance.

    The lock is an ``RLock`` precisely so this nesting cannot deadlock.
    """
    guarded = _Guarded()

    assert guarded.outer() == 1, (
        "A synchronized method must be able to call another one on the same"
        " instance."
    )


def test_synchronized_serializes_concurrent_callers() -> None:
    """Threads calling the same instance never overlap inside the method."""
    guarded = _Guarded()
    threads = [threading.Thread(target=guarded.work) for _ in range(4)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    assert all(not t.is_alive() for t in threads), "All callers must finish"
    assert (
        guarded.calls == 4
    ), f"Every caller must get through exactly once, got {guarded.calls}"
    assert guarded.max_concurrent == 1, (
        "Synchronized calls must never run concurrently, saw "
        f"{guarded.max_concurrent} at once"
    )


def test_synchronized_preserves_the_wrapped_identity() -> None:
    """The decorator keeps the method's name and docstring."""
    assert _Guarded.work.__name__ == "work", (
        "The decorator must keep the method's name, got"
        f" {_Guarded.work.__name__}"
    )
    assert (
        _Guarded.work.__doc__ is not None
    ), "The decorator must keep the method's docstring."
    assert "peak concurrency" in _Guarded.work.__doc__, (
        "The kept docstring must be the original one, got"
        f" {_Guarded.work.__doc__}"
    )


# --------------------------------------------------------------------------
# timeout
# --------------------------------------------------------------------------


@pytest.fixture
def restore_trace() -> Iterator[None]:
    """Restore the ambient trace function after a test perturbs it."""
    original = sys.gettrace()
    yield
    sys.settrace(original)


def test_timeout_none_runs_without_a_deadline() -> None:
    """``milliseconds=None`` disables the decorator entirely."""

    @timeout(None)
    def compute() -> str:
        return "value"

    assert (
        compute() == "value"
    ), "milliseconds=None must disable the decorator, not the call."


def test_timeout_dynamic_none_runs_without_a_deadline() -> None:
    """A dynamic timeout resolving to None also disables the deadline."""

    class Node:
        """Caller whose configured budget is 'no timeout'."""

        budget_ms = None

    @timeout(lambda self: self.budget_ms)
    def compute(self: Node) -> str:
        return "value"

    assert (
        compute(Node()) == "value"
    ), "A dynamic timeout resolving to None must disable the deadline."


def test_timeout_dynamic_requires_a_positional_argument() -> None:
    """A dynamic timeout has nothing to read the budget from without one."""

    @timeout(lambda self: self.budget_ms)
    def compute() -> str:
        return "value"

    with pytest.raises(ValueError, match="at least one positional argument"):
        compute()


def test_timeout_dynamic_reads_the_budget_from_the_first_argument(
    restore_trace: None,
) -> None:
    """The budget comes from the callable applied to the first argument."""

    class Node:
        """Caller carrying its own already-expired budget."""

        budget_ms = 0.0

    @timeout(lambda self: self.budget_ms)
    def compute(self: Node) -> str:
        return "value"

    with pytest.raises(FlowGamesTimeoutError, match="compute timed out"):
        compute(Node())


def test_timeout_trace_returns_within_budget(restore_trace: None) -> None:
    """A call that finishes inside a generous budget returns normally."""

    @timeout(10_000.0)
    def compute() -> str:
        return "value"

    assert (
        compute() == "value"
    ), "A call inside a generous budget must return its value."


def test_timeout_trace_raises_once_the_deadline_has_passed(
    restore_trace: None,
) -> None:
    """A zero budget is already expired when the traced frame starts.

    Anchoring on a zero budget keeps the assertion deterministic: the
    tracer fires on the first event of the wrapped call, with no wall
    clock to race.
    """

    @timeout(0.0)
    def compute() -> str:
        return "value"

    with pytest.raises(FlowGamesTimeoutError, match="compute timed out"):
        compute()


def test_timeout_trace_restores_the_trace_function_after_firing(
    restore_trace: None,
) -> None:
    """A fired timeout still hands the previous trace function back.

    Leaving its tracer installed would silently take over profiling and
    coverage for the rest of the process.
    """

    def sentinel(*args: Any) -> Any:
        """Stand-in trace function that must survive the decorated call."""
        return sentinel

    @timeout(0.0)
    def compute() -> str:
        return "value"

    sys.settrace(sentinel)
    with pytest.raises(FlowGamesTimeoutError):
        compute()

    assert (
        sys.gettrace() is sentinel
    ), "The decorator must restore the trace function it replaced"


def test_timeout_trace_restores_the_trace_function_after_returning(
    restore_trace: None,
) -> None:
    """A call that stays inside its budget also restores the tracer."""

    def sentinel(*args: Any) -> Any:
        """Stand-in trace function that must survive the decorated call."""
        return sentinel

    @timeout(10_000.0)
    def compute() -> str:
        return "value"

    sys.settrace(sentinel)
    assert (
        compute() == "value"
    ), "A call inside its budget must return its value."

    assert (
        sys.gettrace() is sentinel
    ), "The decorator must restore the trace function it replaced"


def test_timeout_thread_returns_the_value_within_budget() -> None:
    """The thread strategy forwards the worker's return value."""

    @timeout(10_000.0, strategy="thread")
    def compute(a: int, b: int) -> int:
        return a + b

    assert compute(2, 3) == 5, (
        "The thread strategy must forward the worker's return value, got"
        f" {compute(2, 3)}"
    )


def test_timeout_thread_raises_when_the_worker_outlives_the_budget() -> None:
    """The caller stops waiting on time even though the worker runs on.

    This is the strategy that covers blocking driver calls: the worker is
    parked on an event until the assertion has run, which pins the
    timeout to the caller's deadline rather than to wall-clock luck.
    """
    release = threading.Event()

    @timeout(1.0, strategy="thread")
    def blocks() -> str:
        release.wait(timeout=10.0)
        return "value"

    try:
        with pytest.raises(FlowGamesTimeoutError, match="blocks timed out"):
            blocks()
    finally:
        release.set()


def test_timeout_thread_propagates_the_worker_exception() -> None:
    """An exception raised by the wrapped function reaches the caller."""

    @timeout(10_000.0, strategy="thread")
    def explode() -> None:
        raise ValueError("driver said no")

    with pytest.raises(ValueError, match="driver said no"):
        explode()


def test_timeout_thread_does_not_block_interpreter_exit() -> None:
    """A process that used the thread strategy exits on its own.

    portal wipes ``concurrent.futures.thread._threads_queues`` on every
    ``ThreadPool.submit`` (poollib.py), which orphans any non-daemon
    executor worker in the process: the exit handler that would wake it
    never finds it, and ``threading._shutdown`` joins it forever. Every
    experiment mixes thread-strategy timeouts with portal RPC, so the
    strategy must not leave a thread that relies on that registry.
    """
    script = (
        "import concurrent.futures.thread\n"
        "from flowgames.utils import timeout\n"
        "quick = timeout(1000, strategy='thread')(lambda: 1)\n"
        "assert quick() == 1, 'the wrapped call itself must work'\n"
        "concurrent.futures.thread._threads_queues.clear()\n"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", script],
            timeout=30.0,
            check=False,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "The interpreter hung at exit: the thread strategy left a "
            "non-daemon worker that nothing wakes once the futures "
            "registry is wiped."
        )
    assert completed.returncode == 0, (
        "The interpreter must exit cleanly after a thread-strategy call "
        f"even with the futures registry wiped, got {completed.stderr}"
    )


def test_timeout_raises_the_requested_exception_type(
    restore_trace: None,
) -> None:
    """``timeout_exc`` replaces the default exception class."""

    class DriverTimeoutError(Exception):
        """Caller-supplied timeout exception."""

    @timeout(0.0, timeout_exc=DriverTimeoutError)
    def compute() -> str:
        return "value"

    with pytest.raises(DriverTimeoutError, match="compute timed out"):
        compute()


def test_timeout_preserves_the_wrapped_identity() -> None:
    """The decorator keeps the function's name and docstring."""

    @timeout(None)
    def compute() -> str:
        """Do the thing."""
        return "value"

    assert (
        compute.__name__ == "compute"
    ), f"The decorator must keep the function's name, got {compute.__name__}"
    assert compute.__doc__ == "Do the thing.", (
        "The decorator must keep the function's docstring, got"
        f" {compute.__doc__}"
    )


# --------------------------------------------------------------------------
# sleep_with_progress
# --------------------------------------------------------------------------


@pytest.fixture
def recorded_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record this thread's sleeps instead of performing them; hush tqdm.

    ``utils.time`` is the stdlib module, so the patch is process-wide: a
    background thread another test left running would otherwise land its
    own sleeps in this list and fail the case for reasons of its own.
    Recording only the calling thread's sleeps keeps the case sealed.
    """
    slept: list[float] = []
    caller = threading.get_ident()

    def record(seconds: float) -> None:
        if threading.get_ident() == caller:
            slept.append(seconds)

    monkeypatch.setattr(utils.time, "sleep", record)
    monkeypatch.setattr(utils, "tqdm", lambda iterable, **kwargs: iterable)
    return slept


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        pytest.param(2.0, [1.0, 1.0], id="whole-seconds-tick-at-1s"),
        pytest.param(3, [1.0, 1.0, 1.0], id="int-duration"),
        pytest.param(0.25, [0.1, 0.1, 0.05], id="fraction-ticks-at-100ms"),
        pytest.param(0.05, [0.05], id="shorter-than-one-tick"),
        pytest.param(0.0, [], id="zero"),
        pytest.param(-1.0, [], id="negative-clamped-to-zero"),
    ],
)
def test_sleep_with_progress_sleeps_for_the_requested_duration(
    recorded_sleeps: list[float], duration: float, expected: list[float]
) -> None:
    """Ticks are 1 s for whole durations and 100 ms otherwise, plus residual.

    A negative duration is clamped to zero rather than looping backwards.
    """
    sleep_with_progress(duration)

    assert recorded_sleeps == pytest.approx(expected), (
        "Ticks must decompose into whole seconds plus the residual, got"
        f" {recorded_sleeps}"
    )
    assert sum(recorded_sleeps) == pytest.approx(
        max(float(duration), 0.0)
    ), "The ticks plus the residual must add up to the requested duration"


def test_sleep_with_progress_labels_the_progress_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's description reaches the progress bar."""
    seen: dict[str, Any] = {}

    def fake_tqdm(iterable: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return iterable

    monkeypatch.setattr(utils.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(utils, "tqdm", fake_tqdm)

    sleep_with_progress(1.0, desc="Filling the channel")

    assert seen["desc"] == "Filling the channel", (
        "The caller's description must reach the progress bar, got"
        f" {seen['desc']}"
    )
    assert (
        seen["unit"] == "s"
    ), f"The progress bar counts seconds, got {seen['unit']}"


# --------------------------------------------------------------------------
# load_network_config
# --------------------------------------------------------------------------

_VALID_CONFIG = """\
from tinyros import TinyNetworkConfig

NETWORK_CONFIG = TinyNetworkConfig(nodes={}, connections={})
"""


def test_load_network_config_returns_the_modules_config(
    tmp_path: Path,
) -> None:
    """A well-formed module yields its ``NETWORK_CONFIG``."""
    path = tmp_path / "network.py"
    path.write_text(_VALID_CONFIG)

    config = load_network_config(str(path))

    assert isinstance(
        config, TinyNetworkConfig
    ), f"A well-formed module must yield its NETWORK_CONFIG, got {type(config)}"
    assert (
        config.nodes == {}
    ), f"The loaded config must be the module's own, got {config.nodes}"


def test_load_network_config_rejects_a_missing_file(tmp_path: Path) -> None:
    """A path that does not exist fails before any import is attempted."""
    with pytest.raises(FileNotFoundError, match="Network config file not"):
        load_network_config(str(tmp_path / "absent.py"))


def test_load_network_config_rejects_a_directory(tmp_path: Path) -> None:
    """An existing path that is not a file is reported as a directory."""
    with pytest.raises(IsADirectoryError, match="Expected a file"):
        load_network_config(str(tmp_path))


def test_load_network_config_rejects_a_non_python_file(tmp_path: Path) -> None:
    """Only ``.py`` files can define a network config."""
    path = tmp_path / "network.txt"
    path.write_text(_VALID_CONFIG)

    with pytest.raises(ValueError, match=r"Expected a \.py file"):
        load_network_config(str(path))


def test_load_network_config_reports_an_unloadable_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spec the import machinery cannot build becomes an ImportError."""
    path = tmp_path / "network.py"
    path.write_text(_VALID_CONFIG)
    monkeypatch.setattr(
        utils, "spec_from_file_location", lambda *args, **kwargs: None
    )

    with pytest.raises(ImportError, match="Cannot load module from"):
        load_network_config(str(path))


def test_load_network_config_requires_the_network_config_name(
    tmp_path: Path,
) -> None:
    """A module without ``NETWORK_CONFIG`` names the symbol it wanted."""
    path = tmp_path / "network.py"
    path.write_text("OTHER = 1\n")

    with pytest.raises(AttributeError, match="NETWORK_CONFIG"):
        load_network_config(str(path))


def test_load_network_config_requires_the_right_type(tmp_path: Path) -> None:
    """``NETWORK_CONFIG`` bound to something else is rejected by type."""
    path = tmp_path / "network.py"
    path.write_text("NETWORK_CONFIG = 42\n")

    with pytest.raises(TypeError, match="must be a TinyNetworkConfig"):
        load_network_config(str(path))


# --------------------------------------------------------------------------
# figure_to_numpy
# --------------------------------------------------------------------------


def test_figure_to_numpy_returns_rgb_pixels_at_figure_resolution() -> None:
    """The rendered figure becomes an (H, W, 3) uint8 array without alpha."""
    fig = Figure(figsize=(2.0, 1.0), dpi=50)
    fig.set_facecolor("red")

    image = figure_to_numpy(fig)

    assert image.shape == (
        50,
        100,
        3,
    ), f"A 2x1 inch figure at 50 dpi must render 100x50 RGB, got {image.shape}"
    assert (
        image.dtype == np.uint8
    ), f"A rendered figure must come back as uint8 pixels, got {image.dtype}"
    np.testing.assert_array_equal(
        image[0, 0],
        np.array([255, 0, 0], dtype=np.uint8),
        err_msg="The figure's face color must survive the conversion",
    )


# --------------------------------------------------------------------------
# main_process_timestamp
# --------------------------------------------------------------------------


class _FakeProcess:
    """Stand-in for ``psutil.Process`` with a scripted parent chain."""

    def __init__(
        self,
        name: str,
        create_time: float,
        parent: _FakeProcess | None = None,
        parent_error: Exception | None = None,
    ) -> None:
        """Script this process's name, creation time and parent behavior."""
        self._name = name
        self._create_time = create_time
        self._parent = parent
        self._parent_error = parent_error

    def name(self) -> str:
        """Return the process name."""
        return self._name

    def create_time(self) -> float:
        """Return the process creation time."""
        return self._create_time

    def parent(self) -> _FakeProcess | None:
        """Return the parent, or raise the scripted psutil error."""
        if self._parent_error is not None:
            raise self._parent_error
        return self._parent


def _expect(create_time: float) -> str:
    """Format a creation time the way ``main_process_timestamp`` does."""
    return datetime.fromtimestamp(create_time).strftime("%Y%m%d_%H%M%S")


@pytest.mark.parametrize(
    "grandparent_name",
    [
        pytest.param("bash", id="shell"),
        pytest.param("systemd", id="init"),
    ],
)
def test_main_process_timestamp_stops_at_the_first_non_python_ancestor(
    monkeypatch: pytest.MonkeyPatch, grandparent_name: str
) -> None:
    """The walk returns the oldest Python ancestor's creation time.

    Every child of one run must stamp the same timestamp, which only
    holds if the walk climbs past intermediate interpreters and stops at
    the first non-Python parent.
    """
    grandparent = _FakeProcess(grandparent_name, 100.0)
    parent = _FakeProcess("python3.11", 200.0, parent=grandparent)
    current = _FakeProcess("python3.11", 300.0, parent=parent)
    monkeypatch.setattr(utils.psutil, "Process", lambda _pid: current)

    assert main_process_timestamp() == _expect(
        200.0
    ), "The walk must stop at the first non-Python ancestor."


def test_main_process_timestamp_treats_pt_main_thread_as_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torch renames the interpreter to ``pt_main_thread``; keep climbing."""
    grandparent = _FakeProcess("bash", 100.0)
    parent = _FakeProcess("pt_main_thread", 200.0, parent=grandparent)
    current = _FakeProcess("python3.11", 300.0, parent=parent)
    monkeypatch.setattr(utils.psutil, "Process", lambda _pid: current)

    assert main_process_timestamp() == _expect(
        200.0
    ), "pt_main_thread is still the interpreter, so the walk must continue."


def test_main_process_timestamp_stops_at_the_top_of_the_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process with no parent stamps its own creation time."""
    current = _FakeProcess("python3.11", 300.0, parent=None)
    monkeypatch.setattr(utils.psutil, "Process", lambda _pid: current)

    assert main_process_timestamp() == _expect(
        300.0
    ), "A process with no parent must stamp its own creation time."


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(utils.psutil.NoSuchProcess(1), id="no-such-process"),
        pytest.param(utils.psutil.AccessDenied(1), id="access-denied"),
    ],
)
def test_main_process_timestamp_stops_when_the_parent_is_unreachable(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """A vanished or unreadable parent ends the walk instead of raising."""
    current = _FakeProcess("python3.11", 300.0, parent_error=error)
    monkeypatch.setattr(utils.psutil, "Process", lambda _pid: current)

    assert main_process_timestamp() == _expect(
        300.0
    ), "An unreachable parent must end the walk instead of raising."


def test_main_process_timestamp_honors_the_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's ``strftime`` format is applied to the resolved time."""
    current = _FakeProcess("python3.11", 300.0, parent=None)
    monkeypatch.setattr(utils.psutil, "Process", lambda _pid: current)

    assert main_process_timestamp("%Y-%m-%d") == datetime.fromtimestamp(
        300.0
    ).strftime(
        "%Y-%m-%d"
    ), "The caller's strftime format must be applied to the resolved time."


def test_read_process_memory_reports_rss_and_uss() -> None:
    """Own-process sampling returns positive resident and unique bytes."""
    memory = read_process_memory(os.getpid())
    assert memory is not None, "The current process must be readable."
    assert memory["rss_b"] > 0, "RSS must be reported in bytes."
    assert 0 < memory["uss_b"] <= memory["rss_b"], "USS is the unshared part."


def test_read_process_memory_returns_none_for_missing_pid() -> None:
    """A pid that no longer exists yields no sample instead of raising."""
    assert read_process_memory(2**22 + 12345) is None, "Dead pid has no sample."

"""General utility functions for FlowGames."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import wraps
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import FrameType
from typing import Any, Literal

import numpy as np
import psutil
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from tinyros import TinyNetworkConfig
from tqdm import tqdm

EPS = 1e-20
POLLING_TIME_S = 10e-6  # 10 microseconds for busy-wait loops


def pick_detected_device(
    detected: Sequence[str], *, device: str, index: int = 0
) -> str:
    """Select one device from a ``detect_port``/``detect_channel`` result.

    Every caller that asks a driver to find its device resolves the answer
    through here, so a device that is absent fails the same way everywhere
    instead of silently falling back to a configured default.

    Args:
        detected: Identifiers the driver reported, in driver order.
        device: Name of the device, used in the error message.
        index: Which of the detected devices to take.

    Returns:
        The selected identifier.

    Raises:
        RuntimeError: If nothing was detected, or fewer than ``index + 1``
            devices were.
    """
    if not detected:
        raise RuntimeError(
            f"detection is set but no {device} was detected. Check that it "
            "is connected and powered, that it enumerates (ls /dev/ttyUSB* "
            "/dev/ttyACM*), and that you are in the 'dialout' group."
        )
    if index >= len(detected):
        raise RuntimeError(
            f"{device} #{index} was requested but only {len(detected)} "
            f"were detected ({list(detected)})."
        )
    return detected[index]


def advance_periodic_deadline(
    *,
    deadline: float,
    period: float,
    completed_at: float,
) -> float:
    """Advance a periodic deadline without accumulating catch-up debt.

    Work that completes before its following slot remains phase-locked to the
    existing grid. If that slot is already due, every missed slot is dropped
    and the schedule is re-anchored one full period after completion. The
    returned deadline is therefore always strictly later than
    ``completed_at``.

    Args:
        deadline: Deadline of the work that just completed.
        period: Positive schedule period in seconds.
        completed_at: Monotonic timestamp after the work completed.

    Returns:
        The next deadline, strictly later than ``completed_at``.

    Raises:
        ValueError: If ``period`` is not positive and finite.
    """
    if not math.isfinite(period) or period <= 0.0:
        raise ValueError("period must be > 0 and finite")

    next_deadline = deadline + period
    if next_deadline <= completed_at:
        return completed_at + period
    return next_deadline


def align_to_period_grid(start_time: float, now: float, period: float) -> float:
    """Return the first period-grid point at or after ``now``.

    The grid is anchored at ``start_time`` with spacing ``period``: its points
    are ``start_time + k * period`` for non-negative integers ``k``. This finds
    the smallest such point that is ``>= now`` using a closed form, so it stays
    O(1) even when ``now`` is millions of periods past ``start_time``.

    When there is no grid to align to -- ``period <= 0.0`` (e.g. an
    event-driven node with no sampling schedule) or ``start_time`` already
    at/after ``now`` -- ``start_time`` is returned unchanged. This is what makes
    the helper safe where a naive ``while start_time < now: start_time +=
    period`` loop would spin forever on a zero-length step.

    Args:
        start_time: Grid anchor in seconds, typically the run start time.
        now: Reference time in seconds; the returned point is ``>= now``.
        period: Grid spacing in seconds. A non-positive value means no grid.

    Returns:
        The first grid point ``>= now``, or ``start_time`` unchanged when
        ``period <= 0.0`` or ``start_time >= now``.
    """
    if period <= 0.0 or start_time >= now:
        return start_time
    return start_time + period * math.ceil((now - start_time) / period)


def main_process_timestamp(fmt: str = "%Y%m%d_%H%M%S") -> str:
    """Get stable timestamp of the main Python process.

    Walks up the process chain while parents are Python interpreters,
    returning the creation time of the oldest Python ancestor. This ensures
    all children of the same main process get the same timestamp.
    """
    proc = psutil.Process(os.getpid())

    while True:
        try:
            parent = proc.parent()
            if parent is None:
                break
            if all(
                s not in parent.name().lower()
                for s in ("python", "pt_main_thread")
            ):
                break
            proc = parent
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break

    return datetime.fromtimestamp(proc.create_time()).strftime(fmt)


def read_process_memory(pid: int) -> dict[str, int] | None:
    """Sample the resident and unique memory of a process.

    Args:
        pid: OS process id to sample.

    Returns:
        ``rss_b`` (resident set size) and ``uss_b`` (memory unique to the
        process) in bytes, or ``None`` when the process has exited or cannot
        be inspected.
    """
    try:
        info = psutil.Process(pid).memory_full_info()
    except (psutil.Error, OSError):
        return None
    return {"rss_b": int(info.rss), "uss_b": int(info.uss)}


def flag_to_bool(value: Any) -> bool:
    """Convert FlowGames flag values to a Python bool.

    FlowGames feedback flags are expected to be scalar booleans.
    However, depending on how values are passed between
    processes, they may sometimes arrive wrapped in a one-element
    list/tuple/array. This helper accepts those wrappers as well.

    For list/tuple inputs, exactly one element is required.

    Args:
        value: The input value to convert to a boolean flag.

    Returns:
        A boolean representation of the input value.

    Raises:
        ValueError: If a list/tuple contains a number of elements different from
        1.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(
                "Expected a single-element list/tuple for a boolean flag, "
                f"got {len(value)} elements."
            )
        return bool(value[0])
    if isinstance(value, np.ndarray):
        return bool(value.item())
    return bool(value)


def to_scalar(value: Any) -> float:
    """Convert FlowGames measurement values to a Python float.

    Measurements may arrive in various formats: scalars, lists, tuples,
    or numpy arrays. This helper normalizes them to a single float value.

    For list/tuple inputs, exactly one element is required.
    For numpy arrays, item() is used to extract the scalar value.

    Args:
        value: The measurement value to convert (can be scalar, list, tuple, or
        ndarray).

    Returns:
        A float representation of the value.

    Raises:
        ValueError: If a list/tuple contains a number of elements different from
        1.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(
                "Expected a single-element list/tuple for a scalar"
                f" measurement, got {len(value)} elements."
            )
        return float(value[0])
    try:
        return float(np.asarray(value).item())
    except Exception:
        return float(value)


# Global lock to make per-instance synchronization lock initialization
# thread-safe.
# This prevents a double initialization of the lock.
_GLOBAL_SYNCHRONIZATION_INIT_LOCK = threading.RLock()


def synchronized(method):
    """Decorator to synchronize method calls using a lock."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        """Acquire the lock, call the method, then release the lock."""
        if not hasattr(self, "_synchronization_lock"):
            with _GLOBAL_SYNCHRONIZATION_INIT_LOCK:
                if not hasattr(self, "_synchronization_lock"):
                    self._synchronization_lock = threading.RLock()
        with self._synchronization_lock:
            return method(self, *args, **kwargs)

    return wrapper


class TimeoutError(Exception):
    """Raised when a timeout occurs in the timeout decorator."""

    pass


def timeout(
    milliseconds: float | None | Callable[[Any], float],
    *,
    timeout_exc: type[Exception] = TimeoutError,
    strategy: Literal["trace", "thread"] = "trace",
) -> Callable:
    """Timeout decorator with two strategies.

    If the decorated function exceeds `milliseconds`, raise `timeout_exc`.

    Strategies
    ----------
    1) strategy="trace" (default)
       Best-effort *in-thread* timeout using `sys.settrace`. The tracer checks
       the
       deadline frequently while Python bytecode is executing and raises if the
       deadline is exceeded.

       Pros:
         - Raises from within the same thread and unwinds the function stack.
         - Works well for pure-Python code and loops.

       Cons:
         - Will NOT interrupt time spent inside C extensions / ctypes / blocking
         driver calls
           (e.g., the EPOS `VCS_*` functions). In those cases, the timeout may
           only trigger
           after control returns to Python (too late).

    2) strategy="thread"
       Runs the call in a fresh daemon thread and waits on it up to the
       deadline.

       Pros:
         - Works even when the function spends most of its time in
         C/ctypes/hardware I/O
           because the *caller* can stop waiting and raise on time.
         - Daemon workers never block interpreter exit, and each call gets
           its own thread, so a timed-out call cannot starve later ones.

       Cons:
         - This is NOT a hard stop: the underlying function continues running in
         the worker
           thread after the caller times out.
         - The worker thread is not killed (Python cannot safely kill threads).
         If calls can
           hang for a long time, it may accumulate blocked workers.

    Args:
        milliseconds: Timeout duration in milliseconds. If None, no timeout is
        applied.
            It can also be a callable receiving the first positional argument of
            the wrapped function (typically `self`) and returning the timeout in
            milliseconds.
        timeout_exc: Exception class to raise on timeout.
        strategy: "trace" or "thread" as described above.
    """

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            timeout_ms = milliseconds
            if callable(milliseconds):
                if not args:
                    raise ValueError(
                        "Dynamic timeout requires at least one positional"
                        " argument."
                    )
                timeout_ms = milliseconds(args[0])

            if timeout_ms is None:
                return fn(*args, **kwargs)

            # For typing.
            assert not callable(
                timeout_ms
            ), "milliseconds callable must return a float or None"

            timeout_s = timeout_ms / 1000.0

            if strategy == "thread":
                # A fresh daemon thread per call, not a ThreadPoolExecutor:
                # executor workers are non-daemon and are woken at exit
                # through the process-global futures registry, which
                # portal's ThreadPool.submit wipes on every call -- an
                # orphaned worker then hangs interpreter shutdown forever.
                outcome: dict[str, Any] = {}
                done = threading.Event()

                def run_in_worker() -> None:
                    try:
                        outcome["value"] = fn(*args, **kwargs)
                    except BaseException as error:  # re-raised in the caller
                        outcome["error"] = error
                    finally:
                        done.set()

                worker = threading.Thread(
                    target=run_in_worker,
                    name=f"timeout-{fn.__name__}",
                    daemon=True,
                )
                worker.start()
                if not done.wait(timeout=timeout_s):
                    # Cannot stop the underlying function; it may still be
                    # running.
                    raise timeout_exc(
                        f"{fn.__name__} timed out after {timeout_ms:.3f}ms"
                    )
                if "error" in outcome:
                    raise outcome["error"]
                return outcome["value"]

            # strategy == "trace"
            deadline = time.perf_counter() + timeout_s
            old_trace = sys.gettrace()

            def tracer(frame: FrameType, event: str, arg):
                if time.perf_counter() >= deadline:
                    raise timeout_exc(
                        f"{fn.__name__} timed out after {timeout_ms:.3f}ms"
                    )
                return tracer

            sys.settrace(tracer)
            try:
                return fn(*args, **kwargs)
            finally:
                sys.settrace(old_trace)

        return wrapper

    return decorator


def sleep_with_progress(duration: float, desc="Waiting"):
    """Sleeps for `duration` seconds, showing a tqdm progress bar.

    Args:
        duration: The duration to sleep in seconds.
        desc: The description for the progress bar.
    """
    duration = max(float(duration), 0.0)

    # if duration is float, we'll update in 0.1 s ticks
    step = 0.1 if not duration.is_integer() else 1.0
    ticks = int(duration / step)
    for _ in tqdm(range(ticks), desc=desc, unit="s"):
        time.sleep(step)

    # Sleep the residual time so total sleep is at least `duration`.
    residual = duration - ticks * step
    if residual > 0:
        time.sleep(residual)


def load_network_config(path_str: str) -> TinyNetworkConfig:
    """Dynamically load a network configuration module from a given path.

    Args:
        path_str: Path to the Python file defining the network configuration.

    Returns:
        TinyNetworkConfig object defined in the module.

    Raises:
        FileNotFoundError: If the file does not exist.
        IsADirectoryError: If the path points to a directory.
        ValueError: If the file is not a .py file.
        ImportError: If the module cannot be loaded.
        AttributeError: If the module does not define NETWORK_CONFIG.
        TypeError: If NETWORK_CONFIG is not a TinyNetworkConfig instance.
    """
    path = Path(path_str).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Network config file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file, got a directory: {path}")
    if path.suffix != ".py":
        raise ValueError(f"Expected a .py file, got: {path}")

    # Name the module to reduce collisions if you load multiple files.
    module_name = f"network_config_{path.stem}"

    spec = spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "NETWORK_CONFIG"):
        raise AttributeError(
            f"Loaded module from {path} does not define required"
            " 'NETWORK_CONFIG'"
        )

    cfg = module.NETWORK_CONFIG
    if not isinstance(cfg, TinyNetworkConfig):
        raise TypeError(
            f"{path}: NETWORK_CONFIG must be a TinyNetworkConfig, got"
            f" {type(cfg)!r}"
        )

    return cfg


def figure_to_numpy(fig: Figure) -> np.ndarray:
    """Convert a matplotlib Figure to an RGB uint8 NumPy array.

    Returns:
        np.ndarray of shape (H, W, 3), dtype=uint8
    """
    canvas = FigureCanvas(fig)
    canvas.draw()

    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)

    img = buf.reshape((h, w, 4))[..., :3]  # drop alpha
    return img

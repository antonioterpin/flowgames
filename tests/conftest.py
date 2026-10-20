"""Conftest.py for tests."""

from __future__ import annotations

import os

# Disable jax GPU memory pre-allocation before any test imports jax (directly
# or via goggles), so GPU-backed tests can share the device instead of jax
# grabbing ~75% of VRAM on first use.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# Point the machine-local overlay at a path that never exists, before any
# module captures it: the suite asserts the committed configs, and a
# developer machine's local.yaml must not leak into them. Tests of the
# overlay itself point this at their own fixtures.
os.environ.setdefault("FLOWGAMES_LOCAL_CONFIG", "/nonexistent/local.yaml")

# Keep the PID registry (flowgames.pids) out of the developer's real
# ~/.cache for the whole suite, subprocess-spawning tests included: test
# runs register plenty of short-lived processes, and their records must
# not mix with the machine's real recovery state. Tests of the registry
# itself override this per test.
import tempfile

os.environ.setdefault(
    "FLOWGAMES_PID_DIR", tempfile.mkdtemp(prefix="flowgames-test-pids-")
)

import socket
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tinyros import TinyNetworkConfig

from tests.support.null_logger import NullLogger

# ──────────────────────────────────────────────────────────────────────────────
# Collection modifier

# Test locations that talk to physical devices when hardware is attached.
# Items under these paths are auto-marked ``live_hw`` during collection.
_LIVE_HW_PATHS = (
    "tests/units/torque/hw/",
    "tests/units/actuation/hw/test_myactuator_hardware.py",
)

# Test locations that assert a timing budget rather than a behavior.
# Items under these paths are auto-marked ``benchmark`` during collection.
_BENCHMARK_PATHS = ("tests/benchmarks/",)


# ──────────────────────────────────────────────────────────────────────────────
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip opt-in tests unless explicitly selected.

    Five opt-in gates:

    - ``run_explicitly``: skipped unless the ``-m`` expression mentions the
      marker.
    - ``integration``: skipped unless ``FLOWGAMES_RUN_SIM_INTEGRATION=1`` is
      set or the ``-m`` expression mentions the marker (the behavior the
      marker description in pyproject.toml documents).
    - ``live_hw``: tests that command physical devices when hardware is
      attached. Auto-applied by path (``_LIVE_HW_PATHS``) so a new hardware
      test file cannot forget the marker; skipped unless
      ``FLOWGAMES_RUN_HW_TESTS=1`` is set or the ``-m`` expression mentions
      the marker. Keeps blanket runs (CI, the pre-push pytest hook, parallel
      local suites) from re-taring or reconfiguring lab devices.
    - ``benchmark``: tests asserting a timing budget. Auto-applied by path
      (``_BENCHMARK_PATHS``); skipped unless the ``-m`` expression mentions
      the marker, since a threshold measured on a loaded machine reports
      noise rather than a regression.
    - ``rl``: tests that train an RL agent (needing the optional
      ``stable-baselines3`` extra); skipped unless the ``-m`` expression
      mentions the marker, so a blanket run on a machine with the extra
      installed does not spend minutes on a training loop.
    """
    selected = config.getoption("-m")
    # The substring checks below are deliberate, not exact matches: any -m
    # expression mentioning a marker (e.g. "run_explicitly and slow", or
    # "not run_explicitly") hands control to pytest's own marker-expression
    # filtering instead of adding a skip. For negations like
    # "not run_explicitly" the net result is the same — pytest deselects the
    # marked tests — while positive selections keep working for compound
    # expressions, where an exact-match check would wrongly skip.
    run_explicitly_selected = bool(selected) and "run_explicitly" in selected
    integration_selected = bool(selected) and "integration" in selected
    integration_env = os.environ.get("FLOWGAMES_RUN_SIM_INTEGRATION") == "1"
    live_hw_selected = bool(selected) and "live_hw" in selected
    live_hw_env = os.environ.get("FLOWGAMES_RUN_HW_TESTS") == "1"
    benchmark_selected = bool(selected) and "benchmark" in selected
    rl_selected = bool(selected) and "rl" in selected

    skip_run_explicitly = pytest.mark.skip(
        reason="Skipped unless explicitly selected with -m run_explicitly"
    )
    skip_integration = pytest.mark.skip(
        reason=(
            "Skipped unless FLOWGAMES_RUN_SIM_INTEGRATION=1 is set or "
            "selected with -m integration"
        )
    )
    skip_live_hw = pytest.mark.skip(
        reason=(
            "Commands physical devices; skipped unless "
            "FLOWGAMES_RUN_HW_TESTS=1 is set or selected with -m live_hw"
        )
    )
    skip_benchmark = pytest.mark.skip(
        reason="Asserts a timing budget; skipped unless selected with "
        "-m benchmark"
    )
    skip_rl = pytest.mark.skip(
        reason="Trains an RL agent; skipped unless selected with -m rl"
    )
    rootpath = config.rootpath
    for item in items:
        rel_path = item.path.relative_to(rootpath).as_posix()
        if any(rel_path.startswith(prefix) for prefix in _LIVE_HW_PATHS):
            item.add_marker(pytest.mark.live_hw)
        if any(rel_path.startswith(prefix) for prefix in _BENCHMARK_PATHS):
            item.add_marker(pytest.mark.benchmark)
        if "run_explicitly" in item.keywords and not run_explicitly_selected:
            item.add_marker(skip_run_explicitly)
        if (
            "integration" in item.keywords
            and not integration_selected
            and not integration_env
        ):
            item.add_marker(skip_integration)
        if (
            "live_hw" in item.keywords
            and not live_hw_selected
            and not live_hw_env
        ):
            item.add_marker(skip_live_hw)
        if "benchmark" in item.keywords and not benchmark_selected:
            item.add_marker(skip_benchmark)
        if "rl" in item.keywords and not rl_selected:
            item.add_marker(skip_rl)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True, scope="session")
def _private_can_bus_locks(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Keep every CAN bus lock the suite takes away from a real run's.

    A driver locks its Kvaser channel in ``FLOWGAMES_CAN_LOCK_DIR``, the
    temp directory by default. Pointing it at a private directory for the
    whole session means no test can block, or be refused by, a run on this
    machine's bus.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(
            "FLOWGAMES_CAN_LOCK_DIR", str(tmp_path_factory.mktemp("can-locks"))
        )
        yield


@pytest.fixture
def pick_free_port() -> Callable[[], int]:
    """Return a function that picks a free port on localhost."""

    def _pick_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    return _pick_free_port


@pytest.fixture
def empty_network_config() -> TinyNetworkConfig:
    """An empty TinyNetworkConfig, for tests that bypass the node runtime."""
    return TinyNetworkConfig(nodes={}, connections={})


@pytest.fixture
def make_node_network_config(
    pick_free_port: Callable[[], int],
) -> Callable[..., TinyNetworkConfig]:
    """Factory for a single-node TinyNetworkConfig on a free port.

    ``_make(name, topics)`` registers ``name`` on a free localhost port and
    declares one subscriber-less publication per topic; ``topics=None``
    declares no connections at all for the node.
    """

    def _make(
        name: str, topics: Iterable[str] | None = None
    ) -> TinyNetworkConfig:
        connections = (
            {} if topics is None else {name: {topic: [] for topic in topics}}
        )
        return TinyNetworkConfig(
            nodes={name: MagicMock(port=pick_free_port(), host="localhost")},
            connections=connections,
        )

    return _make


@pytest.fixture
def null_logger() -> NullLogger:
    """A no-op GogglesLogger, for tests that only need logging silenced."""
    return NullLogger()


@pytest.fixture
def wait_file_exists() -> Callable[[str | Path, float, float], None]:
    """Return a function that waits until a file exists."""

    def _wait(
        path: str | Path,
        timeout_s: float = 3.0,
        poll_s: float = 0.02,
    ) -> None:
        p = Path(path)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            if p.exists():
                return
            time.sleep(poll_s)
        raise AssertionError(
            f"Expected file to exist but it never appeared: {p}"
        )

    return _wait

"""Conftest.py for tests."""

from __future__ import annotations

import os

# Disable jax GPU memory pre-allocation before any test imports jax (directly
# or via goggles), so GPU-backed tests can share the device instead of jax
# grabbing ~75% of VRAM on first use.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import socket
import time
from collections.abc import Callable
from pathlib import Path

import pytest


# ──────────────────────────────────────────────────────────────────────────────
# Collection modifier
# ──────────────────────────────────────────────────────────────────────────────
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip opt-in tests unless explicitly selected.

    Two opt-in gates:

    - ``run_explicitly``: skipped unless the ``-m`` expression mentions the
      marker.
    - ``integration``: skipped unless ``FLOWGAMES_RUN_SIM_INTEGRATION=1`` is
      set or the ``-m`` expression mentions the marker (the behavior the
      marker description in pyproject.toml documents).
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

    skip_run_explicitly = pytest.mark.skip(
        reason="Skipped unless explicitly selected with -m run_explicitly"
    )
    skip_integration = pytest.mark.skip(
        reason=(
            "Skipped unless FLOWGAMES_RUN_SIM_INTEGRATION=1 is set or "
            "selected with -m integration"
        )
    )
    for item in items:
        if "run_explicitly" in item.keywords and not run_explicitly_selected:
            item.add_marker(skip_run_explicitly)
        if (
            "integration" in item.keywords
            and not integration_selected
            and not integration_env
        ):
            item.add_marker(skip_integration)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def pick_free_port() -> Callable[[], int]:
    """Return a function that picks a free port on localhost."""

    def _pick_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    return _pick_free_port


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

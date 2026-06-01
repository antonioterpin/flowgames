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
    """Skip tests unless explicitly selected with -m run_explicitly."""
    selected = config.getoption("-m")
    if selected and "run_explicitly" in selected:
        return
    skip = pytest.mark.skip(
        reason="Skipped unless explicitly selected with -m run_explicitly"
    )
    for item in items:
        if "run_explicitly" in item.keywords:
            item.add_marker(skip)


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

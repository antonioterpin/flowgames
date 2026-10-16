"""Fixtures shared by the load cell tests.

Every test here gets its own CAN bus lock directory, so no test can block,
or be refused by, a real run on this machine's bus, and a driver a test
leaves open cannot hold a lock into the next test.
"""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _own_lock_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own CAN bus locks, so none outlives its test."""
    monkeypatch.setenv("FLOWGAMES_CAN_LOCK_DIR", str(tmp_path))

"""Fixtures for writing replay trajectory files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest


@pytest.fixture
def write_csv() -> Callable[[Path, list[str], list[list[str]]], Path]:
    """Return a function writing a CSV trajectory and yielding its path."""

    def _write(path: Path, header: list[str], rows: list[list[str]]) -> Path:
        lines: list[str] = [",".join(header)] + [",".join(row) for row in rows]
        path.write_text(data="\n".join(lines) + "\n")
        return path

    return _write

"""Record unfiltered load-cell readings and read timed measurement windows.

Rows contain monotonic arrival time, lift and drag in mN, including NaNs.
The reader and writer must use the same machine's monotonic clock and file.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

__all__ = ["RAW_LOG_COLUMNS", "RawLogWriter", "RawReadings"]

RAW_LOG_COLUMNS: tuple[str, ...] = ("time_s", "lift_mn", "drag_mn")
_POLL_S = 0.005


class RawLogWriter:
    """Appends readings to a raw log, one line at a time.

    The file is line-buffered, so a reader sees each reading as soon as
    it is written.
    """

    def __init__(self, path: str | Path) -> None:
        """Opens the log for appending, writing its header if it is new.

        Args:
            path: The CSV; its folder is made if missing.

        Raises:
            OSError: If the file cannot be opened.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        self._file = path.open("a", buffering=1, newline="")
        if new:
            self._file.write(",".join(RAW_LOG_COLUMNS) + "\n")

    def write(self, time_s: float, reading: np.ndarray) -> None:
        """Appends one reading.

        Args:
            time_s: When it arrived, on the machine's monotonic clock.
            reading: ``[lift, drag]`` in mN, NaN for a lost value.
        """
        lift, drag = (float(value) for value in reading)
        self._file.write(f"{time_s!r},{lift!r},{drag!r}\n")

    def close(self) -> None:
        """Closes the log."""
        self._file.close()


class RawReadings:
    """Read successive measurement windows from a growing raw log.

    Windows must be chronological and nonoverlapping. Readings through a
    completed window's end are discarded; a timed-out window can be retried.
    """

    def __init__(self, path: str | Path, *, wait_s: float = 1.0) -> None:
        """Reads ``path``, which may not exist yet.

        Args:
            path: The raw log.
            wait_s: How long a window waits for its last reading.

        Raises:
            ValueError: If ``wait_s`` is not a positive finite time.
        """
        if not (math.isfinite(wait_s) and wait_s > 0):
            raise ValueError(f"wait_s must be a positive time, got {wait_s}.")
        self.path = Path(path)
        self.wait_s = wait_s
        self._offset = 0
        self._rows: list[tuple[float, float, float]] = []

    def window(self, start_s: float, end_s: float) -> np.ndarray:
        """Every reading that arrived from ``start_s`` to ``end_s``.

        A window is complete once a reading from after its end is in the
        log, since the readings arrive in order; until then it waits, up to
        ``wait_s``, for its last reading to be written.

        Args:
            start_s: The window's start, on the machine's monotonic clock.
            end_s: Its end, on the same clock.

        Returns:
            Rows of (time since ``start_s``, lift, drag), s and mN, NaN
            kept.

        Raises:
            TimeoutError: If the log does not reach the end of the window.
        """
        deadline = time.monotonic() + self.wait_s
        self._read_new()
        while not (self._rows and self._rows[-1][0] > end_s):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Raw log {self.path} did not reach {end_s} within "
                    f"{self.wait_s} seconds."
                )
            time.sleep(_POLL_S)
            self._read_new()
        window = [
            (t - start_s, lift, drag)
            for t, lift, drag in self._rows
            if start_s <= t <= end_s
        ]
        self._rows = [row for row in self._rows if row[0] > end_s]
        return np.array(window, dtype=float).reshape(-1, 3)

    def _read_new(self) -> None:
        """Reads the whole lines the log gained; a half line waits."""
        try:
            with self.path.open("rb") as f:
                f.seek(self._offset)
                chunk = f.read()
        except FileNotFoundError:
            return
        end = chunk.rfind(b"\n")
        if end < 0:
            return
        self._offset += end + 1
        for line in chunk[: end + 1].decode().splitlines():
            if not line or line.startswith(RAW_LOG_COLUMNS[0]):
                continue
            t, lift, drag = (float(value) for value in line.split(","))
            self._rows.append((t, lift, drag))

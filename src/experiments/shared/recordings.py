"""Read timed numeric measurements from the run's stored metric events."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np


class RecordedReadings:
    """Read complete episodes from a growing standard run log."""

    def __init__(
        self,
        path: str | Path,
        fields: Sequence[str],
        *,
        wait_s: float = 1.0,
        completion_key: str,
    ) -> None:
        """Select metric fields sharing a scope, step and monotonic timestamp.

        Args:
            path: The run's log.jsonl.
            fields: Ordered metric keys making up one reading.
            wait_s: Maximum time to wait for storage to close an episode.
            completion_key: Metric marking the producer's episode end.

        Raises:
            ValueError: If fields are empty or the wait is invalid.
        """
        if not fields or len(set(fields)) != len(fields):
            raise ValueError("fields must contain distinct metric keys")
        if not math.isfinite(wait_s) or wait_s <= 0:
            raise ValueError("wait_s must be finite and positive")
        self.path = Path(path)
        self.fields = tuple(fields)
        self.wait_s = wait_s
        self.completion_key = completion_key
        self._completed: list[float] = []
        self._offset = 0
        self._rows: list[list[float]] = []
        self._pending: dict[tuple[str, int], dict[str, float]] = {}

    def episode(self, start_s: float) -> np.ndarray:
        """Read every sample through the producer's episode-end marker.

        Reset readings and earlier episodes are excluded. Samples from later
        episodes remain buffered for the next call. No filter history crosses
        episode boundaries.
        """
        if not math.isfinite(start_s):
            raise ValueError("episode requires a finite start_s")
        deadline = time.monotonic() + self.wait_s
        while True:
            self._read_new()
            endings = [end for end in self._completed if end >= start_s]
            if endings:
                end_s = min(endings)
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Stored readings in {self.path} have no completed episode "
                    f"starting at {start_s}"
                )
            time.sleep(0.005)
        selected = [row for row in self._rows if start_s <= row[0] <= end_s]
        self._rows = [row for row in self._rows if row[0] > end_s]
        self._completed = [end for end in self._completed if end > end_s]
        rows = np.asarray(selected, dtype=float).reshape(
            -1, len(self.fields) + 1
        )
        rows[:, 0] -= start_s
        return rows

    def _read_new(self) -> None:
        """Read complete events, pairing vector components by scope and step."""
        try:
            with self.path.open("rb") as stream:
                stream.seek(self._offset)
                chunk = stream.read()
        except FileNotFoundError:
            return
        end = chunk.rfind(b"\n") + 1
        self._offset += end
        for line in chunk[:end].splitlines():
            event = json.loads(line)
            if event.get("kind") != "metric":
                continue
            payload = event.get("payload", {})
            if self.completion_key in payload:
                self._completed.append(float(payload[self.completion_key]))
            selected = {f: payload[f] for f in self.fields if f in payload}
            timestamp = event.get("extra.custom_step", {}).get("monotonic_s")
            if not selected or timestamp is None:
                continue
            key = (event["scope"], event["step"])
            reading = self._pending.setdefault(key, {})
            reading.update(selected)
            if all(f in reading for f in self.fields):
                self._rows.append(
                    [
                        float(timestamp),
                        *[float(reading[f]) for f in self.fields],
                    ]
                )
                del self._pending[key]

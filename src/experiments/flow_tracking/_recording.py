"""Read saved tracking diagnostics and select common-time episode snapshots."""

from __future__ import annotations

import json
import math
import re
import threading
import time
from array import array
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

PREFIX = "vision/reference/"
SIGNALS = (
    "elapsed_s",
    "top_measured",
    "bottom_measured",
    "target",
    "bottom_target",
)
NEEDLES = tuple(f'"{PREFIX}{key}"'.encode() for key in SIGNALS)
SCOPE = re.compile(r"flowgames(?:_payloads)?\.episode(\d+)\.vision")


@dataclass(slots=True)
class Frame:
    """A media reference identified by its offset in the log."""

    id: int
    episode: int
    time: float
    path: str
    kind: str
    valid: bool = True


@dataclass
class Episode:
    """Compact scalar samples and media references, without decoded images."""

    values: array = field(default_factory=lambda: array("d"))
    images: list[Frame] = field(default_factory=list)
    flows: list[Frame] = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    pending_flow: Frame | None = None
    duration: float = 0.0
    overwritten: int = 0


def plot_rows(rows: list) -> list:
    """Reduce long traces while retaining extrema and reference transitions."""
    if len(rows) <= 2400:
        return rows
    keep = {0, len(rows) - 1}
    width = math.ceil(len(rows) / 400)
    for start in range(0, len(rows), width):
        indices = range(start, min(start + width, len(rows)))
        for col in (1, 2):
            keep.add(min(indices, key=lambda i: rows[i][col]))
            keep.add(max(indices, key=lambda i: rows[i][col]))
    for i in range(1, len(rows)):
        if rows[i][3:] != rows[i - 1][3:]:
            keep.update((i - 1, i))
    return [rows[i] for i in sorted(keep)]


class RunIndex:
    """Index appended log data only when a report is requested."""

    def __init__(self, run: Path) -> None:
        self.run = run.resolve()
        self.log = self.run / "log.jsonl"
        self.lock = threading.RLock()
        self.episodes: dict[int, Episode] = {}
        self.frames: dict[int, Frame] = {}
        self.owners: dict[str, Frame] = {}
        self.offset = 0
        self.identity = None
        self.generation = 0
        self.captured_at = 0.0
        config = self.run / ".hydra/config.yaml"
        settings = (
            (YAML(typ="safe").load(config.read_text()) or {})
            if config.is_file()
            else {}
        )
        period = settings.get("flow_tracking", {}).get("switch_period_s")
        self.phase_period = (
            float(period)
            if isinstance(period, (int, float))
            and math.isfinite(period)
            and period > 0
            else None
        )
        vision = settings.get("vision", {})
        height, width = (
            vision.get("flow_input_height"),
            vision.get("flow_input_width"),
        )
        self.flow_aspect = (
            width / height
            if isinstance(height, (int, float))
            and isinstance(width, (int, float))
            and height > 0
            and width > 0
            else 16 / 15
        )

    def refresh(self, limit: int, budget: int = 8 * 1024 * 1024) -> int:
        """Read up to a fixed EOF; leave partial lines for the next refresh."""
        stat = self.log.stat()
        identity = (stat.st_dev, stat.st_ino)
        if self.identity != identity or stat.st_size < self.offset:
            self.episodes.clear()
            self.frames.clear()
            self.owners.clear()
            self.offset = 0
            self.captured_at = 0.0
            self.generation += 1
            self.identity = identity
        with self.log.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read(
                min(budget, max(0, min(stat.st_size, limit) - self.offset))
            )
        end = data.rfind(b"\n") + 1
        for line in data[:end].splitlines(keepends=True):
            position = self.offset
            self.offset += len(line)
            if not (
                any(key in line for key in NEEDLES)
                or b'"vector_field"' in line
                or b'"image"' in line
            ):
                continue
            try:
                self._consume(json.loads(line), position)
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
        return end

    def report(self, times: list[float], tolerance: float) -> dict:
        """Capture all episodes and select surviving frames at common times."""
        with self.lock:
            captured_at = time.time()
            limit = self.log.stat().st_size
            while self.refresh(limit):
                if self.offset >= limit:
                    break
                time.sleep(0.02)
            self.captured_at = captured_at
            episodes = []
            for number, ep in sorted(self.episodes.items()):
                rows = sorted(
                    (
                        list(ep.values[i : i + 5])
                        for i in range(0, len(ep.values), 5)
                    ),
                    key=lambda row: row[0],
                )
                transitions = [
                    rows[i][0]
                    for i in range(1, len(rows))
                    if rows[i][3:] != rows[i - 1][3:]
                ]

                def phase(t: float) -> int:
                    return (
                        int(t // self.phase_period)
                        if self.phase_period
                        else bisect_right(transitions, t)
                    )

                def match(
                    frames: Iterable[Frame], requested: float
                ) -> dict[str, Any] | None:
                    candidates = sorted(
                        (
                            f
                            for f in frames
                            if f.valid
                            and abs(f.time - requested) <= tolerance
                            and phase(f.time) == phase(requested)
                        ),
                        key=lambda f: (abs(f.time - requested), f.time),
                    )
                    for f in candidates:
                        try:
                            self.frame(f.id, self.generation)
                        except (OSError, ValueError, KeyError):
                            continue
                        return {
                            "id": f.id,
                            "time": f.time,
                            "offset": f.time - requested,
                        }
                    return None

                images_a = [
                    f for f in ep.images if f.kind in ("pair", "image1")
                ]
                images_b = [
                    f for f in ep.images if f.kind in ("pair", "image2")
                ]
                episodes.append(
                    {
                        "number": number,
                        "duration": ep.duration,
                        "samples": len(rows),
                        "overwritten": ep.overwritten,
                        "top_mae": (
                            sum(abs(r[1] - r[3]) for r in rows) / len(rows)
                            if rows
                            else None
                        ),
                        "bottom_mae": (
                            sum(abs(r[2] - r[4]) for r in rows) / len(rows)
                            if rows
                            else None
                        ),
                        "series": plot_rows(rows),
                        "snapshots": [
                            {
                                "requested": t,
                                "flow": match(ep.flows, t),
                                "image_a": match(images_a, t),
                                "image_b": match(images_b, t),
                            }
                            for t in times
                        ],
                    }
                )
            return {
                "run": self.run.name,
                "generation": self.generation,
                "captured_at": captured_at,
                "flow_aspect": self.flow_aspect,
                "times": times,
                "tolerance": tolerance,
                "episodes": episodes,
            }

    # Validate the two log event shapes together to keep ownership in one place.
    def _consume(self, event: dict, position: int) -> None:  # noqa: PLR0912
        if not isinstance(event, dict):
            return
        scope = event.get("scope", "")
        match = SCOPE.fullmatch(scope) if isinstance(scope, str) else None
        if not match:
            return
        number = int(match[1])
        kind, payload = event.get("kind"), event.get("payload")
        if kind == "metric" and isinstance(payload, dict):
            values = {
                name: payload[PREFIX + name]
                for name in SIGNALS
                if PREFIX + name in payload
            }
            if not values:
                return
            ep = self.episodes.setdefault(number, Episode())
            if "elapsed_s" in values:
                ep.pending.clear()
            for name, value in values.items():
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):
                    ep.pending[name] = float(value)
            if "elapsed_s" in ep.pending and ep.pending_flow is not None:
                ep.pending_flow.time = ep.pending["elapsed_s"]
                ep.pending_flow = None
            if all(name in ep.pending for name in SIGNALS):
                row = [ep.pending[name] for name in SIGNALS]
                if row[0] >= 0:
                    ep.values.extend(row)
                    ep.duration = max(ep.duration, row[0])
                ep.pending.clear()
        elif kind in ("image", "vector_field") and isinstance(payload, str):
            name, timing = (
                event.get("extra.name", ""),
                event.get("extra.custom_step"),
            )
            if not isinstance(name, str) or not isinstance(timing, dict):
                return
            if re.fullmatch(r"vision/image_pair(?:/episode\d+)?", name):
                media_kind = "pair"
            elif re.fullmatch(r"vision/image[12](?:/episode\d+)?", name):
                media_kind = name.split("/")[1]
            elif name.startswith("vision/reference_flow/episode"):
                media_kind = "flow"
            else:
                return
            timestamp = timing.get("time")
            if (
                not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)
                or timestamp < 0
            ):
                return
            self.safe_path(payload)
            ep = self.episodes.setdefault(number, Episode())
            frame = Frame(
                position, number, float(timestamp), payload, media_kind
            )
            previous = self.owners.get(payload)
            if previous is not None:
                previous.valid = False
                if previous.kind != "flow":
                    self.episodes[previous.episode].overwritten += 1
            self.frames[position] = self.owners[payload] = frame
            if media_kind == "flow":
                ep.flows.append(frame)
                ep.pending_flow = frame
            else:
                ep.images.append(frame)
            ep.duration = max(ep.duration, frame.time)

    def safe_path(self, relative: str) -> Path:
        """Resolve links and restrict media to supported files in this run."""
        path = (self.run / relative).resolve()
        if not path.is_relative_to(self.run) or path.suffix.lower() not in (
            ".npy",
            ".png",
            ".jpg",
            ".jpeg",
        ):
            raise ValueError("Unsupported media path")
        return path

    def frame(self, frame_id: int, generation: int) -> tuple[Frame, Path, int]:
        """Reject replaced logs, overwritten images and changed media files."""
        with self.lock:
            if generation != self.generation:
                raise ValueError("The log was replaced; refresh this report.")
            frame = self.frames[frame_id]
            if not frame.valid:
                raise ValueError(
                    "This image was overwritten by a later recording."
                )
            path = self.safe_path(frame.path)
            stat = path.stat()
            if frame.kind != "flow" and (
                not self.captured_at or stat.st_mtime > self.captured_at
            ):
                raise ValueError(
                    "The image changed after this snapshot; refresh records."
                )
            if stat.st_size > 64 * 1024 * 1024:
                raise ValueError("Frame exceeds the preview size limit.")
            return frame, path, stat.st_mtime_ns

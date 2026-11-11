"""Incremental reading of a run's ``log.jsonl`` for the run viewer.

A :class:`RunIndex` reads one log in the background, once and in chunks; a
growing log continues where reading stopped. It keeps:

- episode series: every metric logged in an episode, on the episode's time;
- step series: every metric logged outside an episode, in the order logged,
  once per episode (the run's summary), per trial (a search) or per
  transport sample;
- warnings and errors, counted by message.

What was read is cached, keyed by the log's path, so a restart resumes.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

CACHE_VERSION = 3

# Episode-series sections by the key's first part, in page order; any other
# first part follows by name.
SERIES_TITLES = {
    "agent0": "Agent",
    "loadcell": "Load cell",
    "measurements": "Measurements",
    "foil": "Foil",
    "propellers": "Propellers",
    "timing": "Timings",
}
# Step-series sections by where they were logged, with their x axis.
STEP_SECTIONS = {
    "summary": ("@episode", "Per episode", "episode"),
    "experiments": ("@trial", "Per trial", "trial"),
    "transport": ("@transport", "Transport", "sample"),
}
# Panels shown first in their section; the rest follow by name.
_PRIORITY = [
    "agent0/reward",
    "agent0/running_avg_reward",
    "agent0/cumulative_reward",
    "agent0/loadcell.forces",
    "agent0/foil.target_angles",
    "agent0/foil.joint_angles",
    "loadcell/forces_mn",
    "measurements/loadcell.forces",
    "measurements/foil.joint_angles",
    "foil/measured_position",
    "foil/command_position",
    "propellers/measured_speed",
    "timing/agent0_cycle_time_s",
    "data_collection/loadcell.forces_reference",
    "scores/mean_reward",
    "scores/lift_to_drag",
    "scores/lift_mn",
    "scores/drag_mn",
]
# Step series shown elsewhere on the page: the score chart, the timing table.
SCORE_KEY = "agent0/score"

_SCOPE = re.compile(
    r'"scope": "flowgames\.(?:episode(\d+)|(summary|experiments|transport))[."]'
)
_EPISODE_SCOPE = re.compile(r"\.episode(\d+)\.")
_WARNING_LEVEL = re.compile(rb'"level": [3-9]\d\b')
_COMPONENT = re.compile(r"^(.*)_(\d+)$")
_TRANSPORT = re.compile(r"^(.*/transport)/(.+)/([^/]+)$")
_MEMORY = re.compile(r"^memory/(.+)_(rss|uss)_b$")
# Values a message repeats with new numbers: decimals and long integers.
# Short integers, such as a motor's ID, stay in the message.
_VARIABLE = re.compile(r"\d+\.\d+|\d{3,}")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_CHUNK_BYTES = 64 * 1024 * 1024
_CACHE_EVERY_S = 30.0

Component = int | str | None


def is_number(value: Any) -> TypeGuard[int | float]:
    """Whether a logged value is a plain number (not a bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_timing(key: str) -> bool:
    """Whether a key is a duration in seconds, drawn in milliseconds."""
    return key.startswith("timing/") and key.endswith("_s")


def split_key(key: str) -> tuple[str, Component]:
    """Split a key into the chart it belongs to and its line on that chart.

    Indexed keys share a chart (``foil/measured_position_3`` is joint 4 of
    ``foil/measured_position``); so do one transport counter across
    channels, and one memory measure across processes.

    Args:
        key: A metric key as logged.

    Returns:
        ``(group, component)``: the chart's key, and the line's index or
        name, or None for a key alone on its chart.
    """
    match = _TRANSPORT.match(key)
    if match is not None:
        return f"{match.group(1)}/{match.group(3)}", match.group(2)
    match = _MEMORY.match(key)
    if match is not None:
        return f"memory/{match.group(2)}_b", match.group(1)
    match = _COMPONENT.match(key)
    if match is not None:
        return match.group(1), int(match.group(2))
    return key, None


def _component_order(component: int | str) -> tuple[int, int, str]:
    """Indices in numeric order, then names in alphabetical order."""
    if isinstance(component, str):
        return 1, 0, component
    return 0, component, ""


def group_keys(keys: list[str]) -> list[dict[str, Any]]:
    """Charts for a set of keys, in page order.

    Args:
        keys: Metric keys of one section.

    Returns:
        One ``{"group", "components", "keys"}`` per chart: the chart's key,
        its lines (None for a single line) and the key of each line.
    """
    scalars: set[str] = set()
    vectors: dict[str, dict[int | str, str]] = {}
    for key in keys:
        group, component = split_key(key)
        if component is None:
            scalars.add(key)
        else:
            vectors.setdefault(group, {})[component] = key
    # A vector named like a scalar: each of its lines gets its own chart.
    for group in [g for g in vectors if g in scalars]:
        scalars.update(vectors.pop(group).values())
    charts: dict[str, dict[str, Any]] = {
        k: {"group": k, "components": None, "keys": [k]} for k in scalars
    }
    for group, lines in vectors.items():
        order = sorted(lines, key=_component_order)
        charts[group] = {
            "group": group,
            "components": order,
            "keys": [lines[c] for c in order],
        }
    rank = {g: i for i, g in enumerate(_PRIORITY)}
    return [
        charts[g]
        for g in sorted(charts, key=lambda g: (rank.get(g, len(rank)), g))
    ]


def series_section(key: str) -> str:
    """The episode-series section a key belongs to: its first part."""
    return key.split("/", 1)[0]


def step_keys(origins: dict[str, str], origin: str) -> list[str]:
    """The step-series keys of one origin that get their own charts.

    The score has its own chart and per-episode durations their table.

    Args:
        origins: Where each step series was logged, by key.
        origin: ``summary``, ``experiments`` or ``transport``.

    Returns:
        The keys, unordered.
    """
    return [
        k
        for k, o in origins.items()
        if o == origin and k != SCORE_KEY and not is_timing(k)
    ]


@dataclass
class Parsed:
    """What a chunk of whole log lines holds.

    Attributes:
        series: ``(key, episode)`` -> times in the episode (s) and values.
        steps: Key -> values logged outside an episode, in order.
        origins: Key -> where its step series was logged.
        durations: Episode -> the latest time logged in it, s.
        messages: ``(level, template)`` -> a warning or error's count, an
            example and the first and last episode it was logged in.
    """

    series: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    steps: dict[str, list[float]] = field(default_factory=dict)
    origins: dict[str, str] = field(default_factory=dict)
    durations: dict[int, float] = field(default_factory=dict)
    messages: dict[tuple[int, str], dict[str, Any]] = field(
        default_factory=dict
    )


def parse_chunk(chunk: bytes) -> Parsed:
    """Parse whole log lines into series, step series and messages.

    Args:
        chunk: Complete lines of a ``log.jsonl``.

    Returns:
        What the lines hold; other kinds of lines are skipped.
    """
    out = Parsed()
    lists: dict[tuple[str, int], tuple[list[float], list[float]]] = {}
    for raw in chunk.splitlines():
        if b'"kind": "metric"' in raw:
            _parse_metric(raw.decode("utf-8", "replace"), lists, out)
        elif b'"kind": "log"' in raw and _WARNING_LEVEL.search(raw):
            _parse_message(raw.decode("utf-8", "replace"), out)
    out.series = {
        k: (np.asarray(ts, dtype=np.float32), np.asarray(vs, dtype=np.float64))
        for k, (ts, vs) in lists.items()
    }
    return out


def _parse_metric(
    line: str,
    lists: dict[tuple[str, int], tuple[list[float], list[float]]],
    out: Parsed,
) -> None:
    match = _SCOPE.search(line)
    if match is None:
        return
    event = json.loads(line)
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return
    if match.group(1) is None:
        for key, value in payload.items():
            if is_number(value):
                out.steps.setdefault(key, []).append(float(value))
                out.origins[key] = match.group(2)
        return
    t = (event.get("extra.custom_step") or {}).get("time")
    if not is_number(t):
        return
    episode, t = int(match.group(1)), float(t)
    if t > out.durations.get(episode, 0.0):
        out.durations[episode] = t
    for key, value in payload.items():
        if is_number(value):
            ts, vs = lists.setdefault((key, episode), ([], []))
            ts.append(t)
            vs.append(float(value))


def _parse_message(line: str, out: Parsed) -> None:
    event = json.loads(line)
    level, message = event.get("level"), event.get("payload")
    if not isinstance(level, int) or level < 30 or not isinstance(message, str):
        return
    text = _ANSI.sub("", message).strip()
    template = _VARIABLE.sub("#", text)[:300]
    match = _EPISODE_SCOPE.search(str(event.get("scope", "")))
    episode = int(match.group(1)) if match else None
    entry = out.messages.setdefault(
        (level, template),
        {
            "level": level,
            "template": template,
            "example": text[:500],
            "count": 0,
            "first": None,
            "last": None,
        },
    )
    entry["count"] += 1
    if episode is not None:
        _widen(entry, episode, episode)


def _widen(entry: dict[str, Any], first: int | None, last: int | None) -> None:
    """Extend a message's episode range to include ``first``..``last``."""
    if first is not None:
        entry["first"] = (
            first if entry["first"] is None else min(entry["first"], first)
        )
    if last is not None:
        entry["last"] = (
            last if entry["last"] is None else max(entry["last"], last)
        )


class RunIndex:
    """What has been read so far from one run's ``log.jsonl``."""

    def __init__(self, log: Path, cache_dir: Path) -> None:
        """Index a log; call :meth:`load_cache` and :meth:`refresh` to read.

        Args:
            log: The run's ``log.jsonl``.
            cache_dir: Folder for the read cache.
        """
        self.log = log
        self.cache_dir = cache_dir
        self.lock = threading.Lock()
        self.reader: threading.Thread | None = None
        self.saved_at = 0.0
        self._reset()

    def _reset(self) -> None:
        """Forget everything read, for a new or replaced log."""
        self.offset = 0
        # The log's size when a read last ended: past the offset when the log
        # ends in a line still being written, which needs no new read.
        self.checked_size = 0
        # key -> episode -> (times in the episode, s; values)
        self.series: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        self.data = Parsed()
        self.version = 0

    # --- persistence -------------------------------------------------- #
    def cache_path(self) -> Path:
        """Where this log's cache is written."""
        digest = hashlib.sha1(str(self.log).encode()).hexdigest()[:16]
        return self.cache_dir / f"{digest}.pkl"

    def load_cache(self) -> None:
        """Resume from the cache, if it matches this log."""
        path = self.cache_path()
        if not path.is_file():
            return
        try:
            data = pickle.loads(path.read_bytes())
        except Exception:  # a stale or broken cache: read the log again
            return
        if (
            not isinstance(data, dict)
            or data.get("version") != CACHE_VERSION
            or data.get("log") != str(self.log)
            or data.get("offset", 0) > self.log.stat().st_size
        ):
            return
        self.offset = data["offset"]
        self.series = data["series"]
        self.data = data["data"]
        self.version = 1

    def save_cache(self) -> None:
        """Write what was read, for the next start."""
        with self.lock:
            blob = pickle.dumps(
                {
                    "version": CACHE_VERSION,
                    "log": str(self.log),
                    "offset": self.offset,
                    "series": self.series,
                    "data": self.data,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path().with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(self.cache_path())
        self.saved_at = time.time()

    # --- reading ------------------------------------------------------ #
    @property
    def reading(self) -> bool:
        """Whether a background read is running."""
        return self.reader is not None and self.reader.is_alive()

    def refresh(self) -> None:
        """Start reading what the log gained, unless a read is running."""
        with self.lock:
            if self.reading:
                return
            try:
                size = self.log.stat().st_size
            except OSError:
                return
            if size in (self.offset, self.checked_size):
                return
            self.reader = threading.Thread(target=self.read, daemon=True)
            self.reader.start()

    def read(self) -> None:
        """Read the log from where reading stopped to its last whole line.

        The cache is written at most every 30 s, so a log that keeps growing
        is not written out again on every read.
        """
        size = self.log.stat().st_size
        if size < self.offset:  # replaced: start again
            with self.lock:
                self._reset()
        with self.log.open("rb") as f:
            while True:
                start = self.offset
                f.seek(start)
                chunk = f.read(_CHUNK_BYTES)
                end = chunk.rfind(b"\n")
                if end < 0:
                    break  # nothing, or no complete line yet
                parsed = parse_chunk(chunk[: end + 1])
                with self.lock:
                    self._merge(parsed)
                    self.offset = start + end + 1
                    self.version += 1
                if time.time() - self.saved_at > _CACHE_EVERY_S:
                    self.save_cache()
        with self.lock:
            self.checked_size = max(size, self.offset)
        if self.offset and time.time() - self.saved_at > _CACHE_EVERY_S:
            self.save_cache()

    def _merge(self, parsed: Parsed) -> None:
        """Add parsed lines; arrays are replaced, never changed in place."""
        for (key, episode), (t_new, v_new) in parsed.series.items():
            per_episode = self.series.setdefault(key, {})
            t, v = t_new, v_new
            if episode in per_episode:
                t0, v0 = per_episode[episode]
                t, v = np.concatenate([t0, t_new]), np.concatenate([v0, v_new])
            if t.size > 1 and bool(np.any(t[1:] < t[:-1])):
                order = np.argsort(t, kind="stable")
                t, v = t[order], v[order]
            per_episode[episode] = (t, v)
        data = self.data
        for key, values in parsed.steps.items():
            data.steps.setdefault(key, []).extend(values)
        data.origins.update(parsed.origins)
        for episode, duration in parsed.durations.items():
            if duration > data.durations.get(episode, 0.0):
                data.durations[episode] = duration
        for key, entry in parsed.messages.items():
            known = data.messages.get(key)
            if known is None:
                data.messages[key] = dict(entry)
                continue
            known["count"] += entry["count"]
            _widen(known, entry["first"], entry["last"])

    # --- what the page asks for --------------------------------------- #
    def snapshot(self) -> tuple[
        dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
        dict[str, list[float]],
        dict[str, str],
        dict[int, float],
    ]:
        """Copies of the read data that later reads leave untouched.

        Returns:
            Episode series, step series, step origins and episode durations.
        """
        with self.lock:
            return (
                {k: dict(v) for k, v in self.series.items()},
                {k: list(v) for k, v in self.data.steps.items()},
                dict(self.data.origins),
                dict(self.data.durations),
            )

    def sections(self) -> list[dict[str, str]]:
        """The metric sections that hold data, in page order.

        Returns:
            One ``{"key", "title", "kind", "x"}`` per section: ``kind`` is
            ``series`` (on episode time) or ``steps`` (per episode, trial or
            sample, named by ``x``).
        """
        with self.lock:
            prefixes = {series_section(k) for k in self.series}
            origins = dict(self.data.origins)
        known = [p for p in SERIES_TITLES if p in prefixes]
        others = sorted(prefixes - set(SERIES_TITLES))
        out = [
            {
                "key": p,
                "title": SERIES_TITLES.get(p, p),
                "kind": "series",
                "x": "s",
            }
            for p in known + others
        ]
        for origin, (key, title, x) in STEP_SECTIONS.items():
            if step_keys(origins, origin):
                out.append(
                    {"key": key, "title": title, "kind": "steps", "x": x}
                )
        return out

    def messages(self) -> list[dict[str, Any]]:
        """Warnings and errors, most severe and most frequent first."""
        with self.lock:
            entries = [dict(e) for e in self.data.messages.values()]
        return sorted(
            entries, key=lambda e: (-e["level"], -e["count"], e["template"])
        )

    def meta(self) -> dict[str, Any]:
        """The run's episodes, sections and timings, and how far it is read."""
        with self.lock:
            durations = dict(self.data.durations)
            scores = list(self.data.steps.get(SCORE_KEY, []))
            timings = {
                k: list(v) for k, v in self.data.steps.items() if is_timing(k)
            }
            offset, version = self.offset, self.version
            n_messages = sum(e["count"] for e in self.data.messages.values())
        size = self.log.stat().st_size
        episodes = [
            {
                "episode": e,
                "duration": durations[e],
                "complete": i < len(scores),
                "score": scores[i] if i < len(scores) else None,
            }
            for i, e in enumerate(sorted(durations))
        ]
        return {
            "version": version,
            "reading": self.reading,
            "progress": offset / size if size else 1.0,
            "episodes": episodes,
            "sections": self.sections(),
            "summary": timings,
            "messages": n_messages,
        }

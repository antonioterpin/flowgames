"""Chart data for the run viewer: one point per pixel, binned on the server.

Episode series are drawn on the run's time (episodes back to back) or on the
episode's time (each episode, or their mean +- 1 std). Step series are drawn
against their index: the episode, trial or transport sample.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from flowgames.run_viewer.logs import (
    STEP_SECTIONS,
    RunIndex,
    group_keys,
    series_section,
    step_keys,
)

_MAX_BINS = 3000
# Points per chart when every episode is drawn: lines x bins stays below.
_EACH_POINTS = 60000
_DIGITS = 5

Series = dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]


def bin_stats(
    x: np.ndarray, v: np.ndarray, edges: np.ndarray
) -> dict[str, np.ndarray]:
    """Count, mean, std, min and max of ``v`` in each edge-to-edge bin.

    Args:
        x: Sorted positions of the values.
        v: The values.
        edges: Bin edges; bin ``i`` holds ``edges[i] <= x < edges[i + 1]``.

    Returns:
        Arrays ``count``, ``mean``, ``std``, ``min`` and ``max``, one value
        per bin; an empty bin's statistics are NaN.
    """
    bins = len(edges) - 1
    out = {
        k: np.full(max(bins, 0), np.nan) for k in ("mean", "std", "min", "max")
    }
    out["count"] = np.zeros(max(bins, 0))
    if bins <= 0 or x.size == 0:
        return out
    i0, i1 = np.searchsorted(x, [edges[0], edges[-1]], side="left")
    x, v = x[i0:i1], v[i0:i1]
    finite = np.isfinite(v)
    if not bool(finite.all()):
        x, v = x[finite], v[finite]
    if x.size == 0:
        return out
    idx = np.searchsorted(x, edges, side="left")
    count = np.diff(idx)
    full = count > 0
    starts, ends, k = idx[:-1][full], idx[1:][full], count[full]
    cs = np.concatenate([[0.0], np.cumsum(v)])
    cs2 = np.concatenate([[0.0], np.cumsum(v * v)])
    mean = (cs[ends] - cs[starts]) / k
    var = np.maximum((cs2[ends] - cs2[starts]) / k - mean * mean, 0.0)
    out["count"][full] = k
    out["mean"][full] = mean
    out["std"][full] = np.sqrt(var)
    # Empty bins have no width in the index, so the next full bin's start
    # is this one's end, and the last one runs to the slice's end.
    out["min"][full] = np.minimum.reduceat(v, starts)
    out["max"][full] = np.maximum.reduceat(v, starts)
    return out


def edges_over(lo: float, hi: float, n: int, avg: str) -> np.ndarray:
    """Bin edges over ``[lo, hi]``: ``n`` bins, or ``avg`` seconds wide.

    Args:
        lo: Start of the range.
        hi: End of the range.
        n: Bins when not averaging (``avg`` is ``auto`` or ``episode``).
        avg: ``auto``, ``episode`` or a bin width in seconds.

    Returns:
        The edges, at most a few thousand bins.
    """
    if hi <= lo:
        hi = lo + 1.0
    width = (hi - lo) / n
    if avg not in ("auto", "episode"):
        width = max(float(avg), (hi - lo) / _MAX_BINS)
    count = max(1, math.ceil((hi - lo) / width))
    return lo + width * np.arange(count + 1)


def zoom_range(
    query: dict[str, str], lo: float, hi: float
) -> tuple[float, float]:
    """The query's zoom ``x0``..``x1``, or the whole ``lo``..``hi``."""
    x0 = float(query["x0"]) if query.get("x0") else lo
    x1 = float(query["x1"]) if query.get("x1") else hi
    return (x0, x1) if x1 > x0 else (lo, hi)


def compact(a: np.ndarray) -> list[float | None]:
    """Values to 5 significant digits, NaN as None: short JSON.

    Args:
        a: Values.

    Returns:
        The rounded values as a list.
    """
    a = np.asarray(a, dtype=np.float64)
    out = np.full(a.shape, np.nan)
    finite = np.isfinite(a)
    nonzero = finite & (a != 0)
    out[finite & (a == 0)] = 0.0
    if bool(nonzero.any()):
        values = a[nonzero]
        # The exponent of the last digit kept; powers of ten are exact,
        # so the rounded value prints as its short decimal.
        last = np.floor(np.log10(np.abs(values))) - (_DIGITS - 1)
        last = np.clip(last, -300, 300)
        small = last < 0
        rounded = np.empty_like(values)
        scale = np.power(10.0, -last[small])
        rounded[small] = np.round(values[small] * scale) / scale
        scale = np.power(10.0, last[~small])
        rounded[~small] = np.round(values[~small] / scale) * scale
        out[nonzero] = rounded
    result: list[float | None] = out.tolist()
    for i in np.flatnonzero(~finite):
        result[i] = None
    return result


def section_view(index: RunIndex, query: dict[str, str]) -> dict[str, Any]:
    """One section's charts, binned for the page.

    Args:
        index: The run's read log.
        query: ``section``; for episode series also ``view`` (``run`` or
            ``episodes``), ``lines``, ``first``, ``last``, ``n``, ``avg``,
            ``x0`` and ``x1``; for step series ``n``.

    Returns:
        The section's panels; see :func:`run_view`, :func:`episodes_view` and
        :func:`steps_view`.
    """
    section = query.get("section", "agent0")
    series, steps, origins, durations = index.snapshot()
    n = max(20, min(int(query.get("n", 600)), 2000))
    for origin, (key, _title, x) in STEP_SECTIONS.items():
        if section == key:
            keys = step_keys(origins, origin)
            return steps_view(steps, group_keys(keys), n, x)
    series = {k: v for k, v in series.items() if series_section(k) == section}
    episodes = sorted(durations)
    first = int(query.get("first", episodes[0] if episodes else 0))
    last = int(query.get("last", episodes[-1] if episodes else 0))
    episodes = [e for e in episodes if first <= e <= last]
    avg = query.get("avg", "auto")
    groups = group_keys(list(series))
    if query.get("view") == "episodes":
        return episodes_view(series, durations, episodes, groups, query, n, avg)
    return run_view(series, durations, episodes, groups, query, n, avg)


def run_view(
    series: Series,
    durations: dict[int, float],
    episodes: list[int],
    groups: list[dict[str, Any]],
    query: dict[str, str],
    n: int,
    avg: str,
) -> dict[str, Any]:
    """Episodes back to back on the run's time.

    Args:
        series: Episode series of the section, by key and episode.
        durations: Each episode's duration, s.
        episodes: The episodes to draw.
        groups: The section's charts, from :func:`group_keys`.
        query: The page's query, for the zoom.
        n: Bins when not averaging.
        avg: ``auto``, ``episode`` or a bin width in seconds.

    Returns:
        ``x`` (bin centres, s), the episode boundaries and one panel per
        chart with each line's binned statistics.
    """
    offsets, total = {}, 0.0
    for e in episodes:
        offsets[e] = total
        total += durations[e]
    lo, hi = zoom_range(query, 0.0, total)
    per_episode_avg = avg == "episode"
    edges = np.empty(0)
    if per_episode_avg:
        # An episode ends at its last sample, where the next one starts, so
        # each is averaged over its own samples rather than binned by time.
        shown = [
            e
            for e in episodes
            if offsets[e] + durations[e] >= lo and offsets[e] <= hi
        ]
        centres = np.array(
            [
                (max(offsets[e], lo) + min(offsets[e] + durations[e], hi)) / 2
                for e in shown
            ]
        )
    else:
        shown = episodes
        edges = edges_over(lo, hi, n, avg)
        centres = (edges[:-1] + edges[1:]) / 2
    stats = ("mean", "min", "max") if avg == "auto" else ("mean", "std")
    panels = []
    for g in groups:
        out = []
        for component, key in zip(g["components"] or [None], g["keys"]):
            per_episode = series.get(key, {})
            if per_episode_avg:
                binned = _episode_means(per_episode, shown, offsets, lo, hi)
            else:
                xs = [
                    per_episode[e][0].astype(np.float64) + offsets[e]
                    for e in episodes
                    if e in per_episode
                ]
                vs = [per_episode[e][1] for e in episodes if e in per_episode]
                x = np.concatenate(xs) if xs else np.empty(0)
                v = np.concatenate(vs) if vs else np.empty(0)
                binned = bin_stats(x, v, edges)
            out.append(
                {"component": component}
                | {s: compact(binned[s]) for s in stats}
            )
        panels.append(
            {"group": g["group"], "components": g["components"], "series": out}
        )
    return {
        "view": "run",
        "x0": lo,
        "x1": hi,
        "x": compact(centres),
        "boundaries": [
            {
                "episode": e,
                "start": offsets[e],
                "end": offsets[e] + durations[e],
            }
            for e in episodes
        ],
        "panels": panels,
    }


def _episode_means(
    per_episode: dict[int, tuple[np.ndarray, np.ndarray]],
    episodes: list[int],
    offsets: dict[int, float],
    lo: float,
    hi: float,
) -> dict[str, np.ndarray]:
    """Mean and std of each episode's values within the zoom ``lo``..``hi``."""
    out = {k: np.full(len(episodes), np.nan) for k in ("mean", "std")}
    for i, e in enumerate(episodes):
        if e not in per_episode:
            continue
        t, v = per_episode[e]
        x = t.astype(np.float64) + offsets[e]
        keep = (x >= lo) & (x <= hi) & np.isfinite(v)
        if bool(keep.any()):
            out["mean"][i] = float(v[keep].mean())
            out["std"][i] = float(v[keep].std())
    return out


def episodes_view(
    series: Series,
    durations: dict[int, float],
    episodes: list[int],
    groups: list[dict[str, Any]],
    query: dict[str, str],
    n: int,
    avg: str,
) -> dict[str, Any]:
    """Episodes on their own time: each one, or their mean +- 1 std.

    Args:
        series: Episode series of the section, by key and episode.
        durations: Each episode's duration, s.
        episodes: The episodes to draw.
        groups: The section's charts, from :func:`group_keys`.
        query: The page's query: ``lines`` (``each`` or the mean) and zoom.
        n: Bins when not averaging.
        avg: ``auto`` or a bin width in seconds.

    Returns:
        The episodes drawn and one panel per chart with its bin centres and,
        per line, every episode's means or their mean and std.
    """
    span = max((durations[e] for e in episodes), default=1.0)
    lo, hi = zoom_range(query, 0.0, span)
    each = query.get("lines") == "each"
    panels = []
    for g in groups:
        components = g["components"] or [None]
        bins = n
        if each:  # keep a chart's points bounded
            lines = max(1, len(episodes) * len(components))
            bins = max(30, min(n, _EACH_POINTS // lines))
        edges = edges_over(lo, hi, bins, "auto" if avg == "episode" else avg)
        out = []
        for component, key in zip(components, g["keys"]):
            per_episode = series.get(key, {})
            means = np.full((len(episodes), len(edges) - 1), np.nan)
            for row, e in enumerate(episodes):
                if e in per_episode:
                    t, v = per_episode[e]
                    means[row] = bin_stats(t.astype(np.float64), v, edges)[
                        "mean"
                    ]
            if each:
                out.append(
                    {
                        "component": component,
                        "episodes": [compact(m) for m in means],
                    }
                )
                continue
            out.append({"component": component} | _across(means))
        panels.append(
            {
                "group": g["group"],
                "components": g["components"],
                "x": compact((edges[:-1] + edges[1:]) / 2),
                "series": out,
            }
        )
    return {
        "view": "episodes",
        "x0": lo,
        "x1": hi,
        "episodes": episodes,
        "panels": panels,
    }


def _across(means: np.ndarray) -> dict[str, Any]:
    """Mean and std across episodes (rows) of each bin, ignoring gaps."""
    seen = np.isfinite(means)
    count = seen.sum(axis=0)
    total = np.where(seen, means, 0.0).sum(axis=0)
    nan = np.full(count.shape, np.nan)
    mean = np.divide(total, count, out=nan.copy(), where=count > 0)
    dev = np.where(seen, (means - mean) ** 2, 0.0).sum(axis=0)
    std = np.sqrt(np.divide(dev, count, out=nan.copy(), where=count > 0))
    return {"mean": compact(mean), "std": compact(std), "count": count.tolist()}


def steps_view(
    steps: dict[str, list[float]],
    groups: list[dict[str, Any]],
    n: int,
    x: str,
) -> dict[str, Any]:
    """Step series against their index, 1 for the first value logged.

    A line with at most ``n`` values is sent whole; a longer one is binned
    into ``n`` bins with their mean, min and max.

    Args:
        steps: Step series by key.
        groups: The section's charts, from :func:`group_keys`.
        n: Most points per line.
        x: What the index counts: ``episode``, ``trial`` or ``sample``.

    Returns:
        ``x`` and one panel per chart with each line's ``x`` and values.
    """
    panels = []
    for g in groups:
        out = []
        for component, key in zip(g["components"] or [None], g["keys"]):
            values = np.asarray(steps.get(key, []), dtype=np.float64)
            index = np.arange(1, values.size + 1, dtype=np.float64)
            if values.size <= n:
                out.append(
                    {
                        "component": component,
                        "x": compact(index),
                        "mean": compact(values),
                    }
                )
                continue
            edges = np.linspace(0.5, values.size + 0.5, n + 1)
            binned = bin_stats(index, values, edges)
            out.append(
                {
                    "component": component,
                    "x": compact((edges[:-1] + edges[1:]) / 2),
                }
                | {s: compact(binned[s]) for s in ("mean", "min", "max")}
            )
        panels.append(
            {"group": g["group"], "components": g["components"], "series": out}
        )
    return {"view": "steps", "x": x, "panels": panels}

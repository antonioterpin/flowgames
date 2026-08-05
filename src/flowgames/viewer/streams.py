"""Buffer the latest value from each viewer observation topic.

The viewer agent pulls a full observation from the env at ``poll_hz`` and feeds
it here via :meth:`TopicStreamBuffer.ingest`; the Flask layer re-serves it. Two
stream families are buffered:

- *image* streams (camera images, estimated flow): only the most recent frame
  is kept, re-served as MJPEG.
- *numeric* series (torque, commanded vs. feedback): a short sliding window of
  ``(perf_counter, value)`` samples is kept, re-served as JSON for plotting.
"""

from __future__ import annotations

import threading
from bisect import bisect_right
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

# Bound to module attributes (not looked up through the shared stdlib module)
# so tests can monkeypatch the buffer's clock without touching other modules.
from time import monotonic, perf_counter
from typing import Any, ClassVar

import cv2
import goggles as gg
import numpy as np

# Hard cap on samples kept per numeric series, behind the time-based
# ``retention_s`` eviction: a bound on memory even if retention is disabled
# or a topic bursts far above its nominal publish rate.
_SERIES_MAXLEN = 4000

# Cap on samples served per get_series call: the frontend draws a panel a few
# hundred pixels wide, so more points only inflate the JSON payload. Bounds
# the /api/state cost regardless of a topic's publish rate (e.g. 100 Hz).
_SERIES_MAX_POINTS = 1000


@dataclass(frozen=True)
class StreamSpec:
    """Specification for a single image stream."""

    name: str
    topic: str
    kind: str
    shape: tuple[int, int] | None = None
    transform: Callable[[Any], np.ndarray] | None = None


@dataclass(frozen=True)
class SeriesSpec:
    """Specification for a single numeric series within a panel.

    Attributes:
        name: Unique series key (``"<panel>/<label>"``).
        panel: Panel this series is drawn in.
        label: Series label shown in the panel legend.
        topic: Bus topic carrying the value.
        kind: How to extract a scalar -- ``"scalar"`` (the message is a float),
            ``"action"`` (a ``{motor_id: value}`` dict, keyed by ``motor_id``),
            or ``"feedback"`` (an array, indexed by ``index``).
        motor_id: Motor id for ``"action"`` kind.
        index: Array index for ``"feedback"`` kind.
        scale: Multiplier applied to the extracted value (e.g. ``1/max_rpm``
            to normalize an RPM feedback onto the commanded ``[-1, 1]`` scale
            so the two can be overlaid).
    """

    name: str
    panel: str
    label: str
    topic: str
    kind: str
    motor_id: int | None = None
    index: int = 0
    scale: float = 1.0


@dataclass(frozen=True)
class StreamConfig(gg.PrettyConfig):
    """Configuration for the streams + numeric series the viewer serves."""

    _valid_kinds: ClassVar[set[str]] = {"image", "flow"}
    _valid_series_kinds: ClassVar[set[str]] = {"scalar", "action", "feedback"}
    streams: list[StreamSpec]
    series: list[SeriesSpec] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Validate the StreamConfig fields."""
        if self.series is None:
            object.__setattr__(self, "series", [])
        for spec in self.streams:
            if spec.kind not in self._valid_kinds:
                raise ValueError(f"Invalid stream kind: {spec.kind}")
        for s in self.series:
            if s.kind not in self._valid_series_kinds:
                raise ValueError(f"Invalid series kind: {s.kind}")
            if s.kind == "action" and s.motor_id is None:
                raise ValueError(
                    f"Series '{s.name}' (action) requires 'motor_id'."
                )

    @property
    def topics(self) -> set[str]:
        """All topics referenced by streams and series."""
        return {s.topic for s in self.streams} | {s.topic for s in self.series}


class TopicStreamBuffer:
    """Latest-frame / value-window buffer fed by the viewer agent's pull loop.

    A plain object (no bus node): the viewer agent's ``get_obs`` pull-loop hands
    in each observation via :meth:`ingest`, and the Flask layer reads it via
    :meth:`get_latest` / :meth:`get_series` / :meth:`get_hz`. The viewer never
    subscribes on the bus, so it can never back-pressure a publisher -- a slow
    viewer just pulls less often and skips frames.
    """

    def __init__(
        self,
        *,
        stream_config: StreamConfig,
        retention_s: float | None = None,
    ) -> None:
        """Initialize the buffer from a StreamConfig.

        Args:
            stream_config: StreamConfig defining the streams and series.
            retention_s: Drop samples older than this once newer ones arrive
                (None keeps everything up to the per-series cap). The readers
                only ever need the frontend's plot window plus the rate
                window, so serving more just inflates every ``/api/state``
                copy and its JSON payload.
        """
        self.stopping = False
        self.stream_config = stream_config
        self._retention_s = retention_s

        # Keep all specs for each topic so multiple visualizations can be
        # derived from the same incoming message (e.g. flow vorticity +
        # magnitude, or commanded + feedback that share a panel).
        self._specs_by_topic: dict[str, list[StreamSpec]] = {}
        for spec in stream_config.streams:
            self._specs_by_topic.setdefault(spec.topic, []).append(spec)
        self._series_by_topic: dict[str, list[SeriesSpec]] = {}
        for s in stream_config.series:
            self._series_by_topic.setdefault(s.topic, []).append(s)

        self._lock = threading.Lock()
        # Wakes MJPEG clients blocked in next_jpeg when a new frame arrives.
        self._cond = threading.Condition(self._lock)
        # Raw frames as received. The (potentially expensive) transform/resize
        # is applied lazily in get_latest -- on the serving thread, cached per
        # frame -- so ingest stays cheap and the measured frame rate reflects
        # the true pull rate, not the render cost.
        self._raw: dict[str, np.ndarray] = {}
        self._frame_seq: dict[str, int] = {}
        self._tx_cache: dict[str, tuple[int, np.ndarray]] = {}
        # Encoded JPEG per stream, keyed by frame seq: encoding happens once
        # per frame no matter how many MJPEG clients are connected. The
        # per-stream encode lock serializes encoders so concurrent clients
        # wait for the cache instead of duplicating the work.
        self._jpg_cache: dict[str, tuple[int, bytes]] = {}
        self._encode_locks: dict[str, threading.Lock] = {
            s.name: threading.Lock() for s in stream_config.streams
        }
        self._spec_by_name: dict[str, StreamSpec] = {
            s.name: s for s in stream_config.streams
        }
        # Arrival timestamps per image stream, so the viewer can show the
        # measured frame rate (image frames carry no sample time of their own).
        self._frame_ts: dict[str, deque[float]] = {
            s.name: deque(maxlen=_SERIES_MAXLEN) for s in stream_config.streams
        }
        self._series: dict[str, deque[tuple[float, float]]] = {
            s.name: deque(maxlen=_SERIES_MAXLEN) for s in stream_config.series
        }
        # Cumulative env-side arrival counts per stream/series, sampled at
        # each poll. The freshness protocol delivers at most one sample per
        # poll, so bursty arrivals coalesce and sample counting undercounts;
        # count deltas measure the true topic rate at any publish rate.
        self._counts: dict[str, deque[tuple[float, int]]] = {
            name: deque(maxlen=_SERIES_MAXLEN)
            for name in (
                *(s.name for s in stream_config.streams),
                *(s.name for s in stream_config.series),
            )
        }

    def ingest(
        self,
        obs: dict[str, Any],
        new_topics: set[str] | None = None,
        counts: dict[str, int] | None = None,
    ) -> None:
        """Feed one get_obs observation (topic -> value) into the buffer.

        Called by the viewer agent's pull loop: for each topic present in the
        observation, store the latest image frame(s) and append the numeric
        series sample(s). When ``new_topics`` is given, only those topics are
        ingested, so re-polled (unchanged) values do not inflate the measured
        per-stream rates. Topics absent from this observation are unchanged.

        Args:
            obs: Observation dict mapping topic name to its latest value.
            new_topics: Topics with a fresh value this poll (derived from
                ``feedback.obs_freshness``); None ingests everything.
            counts: Cumulative env-side arrival count per topic (from
                ``feedback.obs_counts``). Recorded every poll so
                :meth:`get_hz` can measure the true topic rate even when
                bursty arrivals coalesce into one fresh sample.
        """
        now = perf_counter()
        cutoff = None if self._retention_s is None else now - self._retention_s
        with self._lock:
            if counts is not None:
                self._ingest_counts(counts, now, cutoff)
            stored_frame = False
            for topic, value in obs.items():
                if new_topics is not None and topic not in new_topics:
                    continue
                for spec in self._specs_by_topic.get(topic, []):
                    self._ingest_frame(spec, value, now, cutoff)
                    stored_frame = True
                for series in self._series_by_topic.get(topic, []):
                    self._ingest_sample(series, value, now, cutoff)
            if stored_frame:
                self._cond.notify_all()

    def _ingest_counts(
        self, counts: dict[str, int], now: float, cutoff: float | None
    ) -> None:
        """Record the env-side arrival count of each stream and series.

        Args:
            counts: Cumulative arrival count per topic.
            now: Arrival timestamp shared by this poll.
            cutoff: Drop samples older than this, or None to keep them all.
        """
        for topic, count in counts.items():
            for spec in self._specs_by_topic.get(topic, []):
                self._append_count(spec.name, now, count, cutoff)
            for series in self._series_by_topic.get(topic, []):
                self._append_count(series.name, now, count, cutoff)

    def _ingest_frame(
        self,
        spec: StreamSpec,
        value: Any,
        now: float,
        cutoff: float | None,
    ) -> None:
        """Store one image frame and record its arrival time (lock held).

        Args:
            spec: The image stream the frame belongs to.
            value: The raw message carrying the frame.
            now: Arrival timestamp shared by this poll.
            cutoff: Drop arrival times older than this, or None to keep them.
        """
        self._store_frame(spec, value)
        arrivals = self._frame_ts[spec.name]
        arrivals.append(now)
        if cutoff is not None:
            while arrivals and arrivals[0] < cutoff:
                arrivals.popleft()

    def _ingest_sample(
        self,
        series: SeriesSpec,
        value: Any,
        now: float,
        cutoff: float | None,
    ) -> None:
        """Append one numeric sample, dropping a malformed payload.

        Args:
            series: The numeric series the sample belongs to.
            value: The raw message the scalar is extracted from.
            now: Arrival timestamp shared by this poll.
            cutoff: Drop samples older than this, or None to keep them all.
        """
        extracted = _extract_scalar(series, value)
        if extracted is None:
            return
        samples = self._series[series.name]
        samples.append((now, extracted))
        if cutoff is not None:
            while samples and samples[0][0] < cutoff:
                samples.popleft()

    def _append_count(
        self, name: str, now: float, count: int, cutoff: float | None
    ) -> None:
        """Record one cumulative-arrival-count sample (lock held)."""
        samples = self._counts[name]
        samples.append((now, count))
        if cutoff is not None:
            while samples and samples[0][0] < cutoff:
                samples.popleft()

    def _store_frame(self, spec: StreamSpec, msg: Any) -> None:
        """Store the raw frame (transform is deferred to get_latest)."""
        self._raw[spec.name] = np.array(msg)
        self._frame_seq[spec.name] = self._frame_seq.get(spec.name, 0) + 1

    def _transform_frame(self, spec: StreamSpec, raw: np.ndarray) -> np.ndarray:
        """Apply the stream's transform + optional resize to a raw frame."""
        frame = raw
        if spec.transform is not None:
            frame = spec.transform(frame)
        # Nearest-neighbor so low-res diagnostic maps stay intentionally
        # pixelated. shape is (H, W); cv2.resize expects (W, H).
        shape = spec.shape
        if shape is not None and frame.shape[:2] != shape:
            frame = cv2.resize(
                frame, shape[::-1], interpolation=cv2.INTER_NEAREST
            )
        return frame

    def get_latest(self, name: str) -> np.ndarray | None:
        """Return the latest frame for an image stream, transformed + resized.

        The transform/resize runs here (on the serving thread, cached per raw
        frame) rather than in ingest, so a slow render never throttles intake.

        Args:
            name: Name of the stream.

        Returns:
            Latest frame as a numpy ndarray, or None if no frame received yet.
        """
        with self._lock:
            raw = self._raw.get(name)
            seq = self._frame_seq.get(name, 0)
            cached = self._tx_cache.get(name)
        if raw is None:
            return None
        if cached is not None and cached[0] == seq:
            return cached[1]
        frame = self._transform_frame(self._spec_by_name[name], raw)
        with self._lock:
            self._tx_cache[name] = (seq, frame)
        return frame

    def next_jpeg(
        self, name: str, last_seq: int, timeout_s: float
    ) -> tuple[int, bytes] | None:
        """Block until the stream has a frame newer than ``last_seq``.

        The MJPEG loop serves through this instead of polling get_latest on
        a timer: clients sleep between frames and every frame is encoded
        once (cached per seq, shared across clients), so serving costs the
        source frame rate -- not clients x timer -- in transform/encode work.

        Args:
            name: Name of the stream.
            last_seq: Frame seq the client has already served (0 = none).
            timeout_s: Give up after this long without a newer frame.

        Returns:
            ``(seq, jpeg_bytes)`` for the newest frame, or None on timeout
            or on stop().
        """
        deadline = monotonic() + timeout_s
        while True:
            with self._cond:
                while (
                    not self.stopping
                    and self._frame_seq.get(name, 0) == last_seq
                ):
                    remaining = deadline - monotonic()
                    if remaining <= 0 or not self._cond.wait(remaining):
                        return None
                if self.stopping:
                    return None
                seq = self._frame_seq.get(name, 0)
                cached = self._jpg_cache.get(name)
            if cached is not None and cached[0] == seq:
                return cached
            # Transform + encode outside the buffer lock so ingest never
            # waits on them; the per-stream encode lock serializes clients,
            # so a concurrent one blocks briefly and then serves the cache.
            encode_lock = self._encode_locks.get(name)
            if encode_lock is not None:
                with encode_lock:
                    with self._lock:
                        cached = self._jpg_cache.get(name)
                    if cached is not None and cached[0] >= seq:
                        return cached
                    frame = self.get_latest(name)
                    if frame is not None:
                        ok, jpg = cv2.imencode(".jpg", frame)
                        if ok:
                            entry = (seq, jpg.tobytes())
                            with self._lock:
                                self._jpg_cache[name] = entry
                            return entry
            # This frame can't be served (unknown stream or a failed
            # encode): skip it and block for a newer one instead of handing
            # the caller a None it would immediately retry in a hot loop.
            last_seq = seq

    def has_frame(self, name: str) -> bool:
        """Whether the stream has received at least one frame."""
        with self._lock:
            return name in self._raw

    def stop(self) -> None:
        """Stop serving and wake blocked clients so their threads exit."""
        with self._cond:
            self.stopping = True
            self._cond.notify_all()

    def get_series(
        self,
        name: str,
        since: float | None = None,
        max_points: int = _SERIES_MAX_POINTS,
    ) -> list[list[float]]:
        """Return the sliding window of ``[t, v]`` samples for a series.

        With ``since``, only samples strictly newer are returned: a polling
        frontend keeps its own rolling buffer and fetches small deltas
        instead of re-receiving the window every poll. At most
        ``max_points`` samples are returned either way: a high-rate series
        is thinned by striding (newest sample always kept, for the
        readouts), bounding the serialization cost no matter how fast the
        topic publishes.

        Args:
            name: Series key (``"<panel>/<label>"``).
            since: Return only samples newer than this timestamp (the
                ``now`` of the caller's previous poll); None returns the
                full retained window.
            max_points: Cap on the number of samples returned.

        Returns:
            List of ``[perf_counter, value]`` pairs (possibly empty),
            oldest first.
        """
        # Snapshot under the lock (a C-speed copy); slice, thin, and build
        # the JSON-able pairs outside it so ingest never waits on that.
        with self._lock:
            samples = list(self._series.get(name, ()))
        if since is not None:
            samples = samples[
                bisect_right(samples, since, key=lambda s: s[0]) :
            ]
        if len(samples) > max_points:
            stride = -(-len(samples) // max_points)
            samples = samples[::-1][::stride][::-1]
        return [[t, v] for t, v in samples]

    def get_hz(self, name: str, window_s: float = 5.0) -> float:
        """Measured topic rate (Hz) over the last ``window_s`` seconds.

        Preferred source: env-side arrival-count deltas (see
        :meth:`ingest`'s ``counts``), which measure the true publish rate
        even when bursty arrivals coalesce into one fresh sample per poll.
        Without counts, falls back to sample inter-arrival times -- the
        rate at which the pull loop delivered the stream. Works for both
        numeric series and image streams.

        Args:
            name: Series key (``"<panel>/<label>"``) or image-stream name.
            window_s: Trailing window over which to measure the rate.

        Returns:
            Measured rate in Hz, or ``0.0`` with fewer than two samples.
        """
        # Snapshot under the lock (a C-speed copy); unpack outside it so
        # ingest never waits on the conversion.
        pairs: list[tuple[float, float]] | None = None
        with self._lock:
            now = perf_counter()
            count_samples = list(self._counts.get(name, ()))
            series = self._series.get(name)
            if series is not None:
                pairs = list(series)
                frame_times: list[float] = []
            else:
                frame_times = list(self._frame_ts.get(name, ()))
        # Anchor the window at *now*, not the last sample, so the badge decays
        # to 0 (and auto-hides) once a stream goes quiet -- a dead node should
        # read 0 Hz, not freeze at its last measured rate.
        horizon = now - window_s
        recent_counts = [(t, c) for t, c in count_samples if t >= horizon]
        if len(recent_counts) >= 2:
            # A counter rewind (e.g. a restarted env) would read as a
            # negative rate; measure only the monotonic tail segment.
            start = 0
            for i in range(1, len(recent_counts)):
                if recent_counts[i][1] < recent_counts[i - 1][1]:
                    start = i
            segment = recent_counts[start:]
            if len(segment) < 2:
                return 0.0
            (t0, c0), (t1, c1) = segment[0], segment[-1]
            return (c1 - c0) / (t1 - t0) if t1 > t0 else 0.0
        times = [t for t, _ in pairs] if pairs is not None else frame_times
        recent = [t for t in times if t >= horizon]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0


def _extract_scalar(spec: SeriesSpec, msg: Any) -> float | None:
    """Extract one scalar from a bus message per the series kind."""
    try:
        if spec.kind == "scalar":
            return float(msg) * spec.scale
        if spec.kind == "action":
            value = msg[str(spec.motor_id)]
            return float(value) * spec.scale
        if spec.kind == "feedback":
            arr = np.asarray(msg).ravel()
            if arr.size <= spec.index:
                return None
            return float(arr[spec.index]) * spec.scale
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return None

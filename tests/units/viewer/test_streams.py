"""Unit tests for flowgames.viewer.streams numeric-series helpers."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from flowgames.viewer import streams as streams_mod
from flowgames.viewer.streams import (
    SeriesSpec,
    StreamConfig,
    StreamSpec,
    TopicStreamBuffer,
    _extract_scalar,
)


def _series(kind: str, **kw) -> SeriesSpec:
    """Build a SeriesSpec with sensible defaults for the given kind."""
    return SeriesSpec(
        name="p/s", panel="p", label="s", topic="t", kind=kind, **kw
    )


def test_extract_scalar_reads_a_plain_float() -> None:
    """A 'scalar' series casts the message straight to float."""
    assert (
        _extract_scalar(_series("scalar"), 1.5) == 1.5
    ), "a scalar message must cast straight to float"


def test_extract_action_indexes_by_motor_id() -> None:
    """An 'action' series reads the message dict by motor id (string key)."""
    spec = _series("action", motor_id=1)
    assert _extract_scalar(spec, {"0": 0.1, "1": 0.42}) == pytest.approx(
        0.42
    ), "an action series must read the dict by its motor id"


def test_extract_feedback_indexes_into_the_array() -> None:
    """A 'feedback' series reads the configured index of the array."""
    spec = _series("feedback", index=1)
    assert _extract_scalar(spec, np.array([0.0, 0.3])) == pytest.approx(
        0.3
    ), "a feedback series must read the configured array index"


def test_extract_returns_none_on_bad_payload() -> None:
    """Malformed payloads are dropped (None) rather than raising."""
    assert (
        _extract_scalar(_series("action", motor_id=9), {"1": 0.4}) is None
    ), "an unknown motor id must extract nothing"
    assert (
        _extract_scalar(_series("feedback", index=5), np.array([0.1])) is None
    ), "an out-of-range feedback index must extract nothing"
    assert (
        _extract_scalar(_series("scalar"), "not-a-number") is None
    ), "a non-numeric scalar payload must extract nothing"


def test_stream_config_rejects_action_without_motor_id() -> None:
    """An 'action' series must declare a motor id."""
    with pytest.raises(ValueError, match="requires 'motor_id'"):
        StreamConfig(streams=[], series=[_series("action")])


def test_stream_config_topics_unions_streams_and_series() -> None:
    """The topics property unions stream and series topics."""
    cfg = StreamConfig(streams=[], series=[_series("scalar")])
    assert cfg.topics == {"t"}, "topics must union streams and series"


def _image_buffer(**kw) -> TopicStreamBuffer:
    """A buffer with one raw image stream on topic ``/t``."""
    spec = StreamSpec(name="s", topic="/t", kind="image")
    return TopicStreamBuffer(stream_config=StreamConfig(streams=[spec]), **kw)


def _frame(fill: int = 0) -> np.ndarray:
    """A small grayscale frame."""
    return np.full((8, 8), fill, dtype=np.uint8)


def test_ingest_evicts_samples_older_than_retention(monkeypatch) -> None:
    """Samples older than ``retention_s`` fall off on ingest.

    The frontend only plots ``window_seconds`` of data, so the buffer must
    not accumulate (and later serve) minutes of history per series -- that
    is what made every ``/api/state`` poll copy and serialize thousands of
    stale samples while ``ingest`` waited on the lock (issue #107).
    """
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    spec = StreamSpec(name="s", topic="/t", kind="image")
    series = _series("scalar")
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[spec], series=[series]),
        retention_s=10.0,
    )
    for t in range(21):
        clock["now"] = float(t)
        buffer.ingest({"t": float(t), "/t": _frame()})

    samples = buffer.get_series("p/s")
    assert [t for t, _ in samples] == [
        float(t) for t in range(10, 21)
    ], "only samples within retention_s of the newest ingest must survive"
    assert (
        len(buffer._frame_ts["s"]) == 11
    ), "image arrival timestamps must be bounded by retention_s too"


def test_get_series_without_retention_keeps_history(monkeypatch) -> None:
    """With no ``retention_s`` the series only obeys the hard cap."""
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[], series=[_series("scalar")])
    )
    for t in range(50):
        clock["now"] = float(t)
        buffer.ingest({"t": float(t)})

    assert (
        len(buffer.get_series("p/s")) == 50
    ), "without retention_s every ingested sample must survive"


def test_get_series_thins_to_max_points_keeping_newest(monkeypatch) -> None:
    """A high-rate series is strided down to ``max_points`` samples.

    The frontend draws a few hundred pixels per panel, so serving every
    sample of a fast topic (e.g. 100 Hz over a 20 s window) only inflates
    the /api/state serialization cost -- the stall source behind issue
    #107. The newest sample must survive thinning (it feeds the readouts).
    """
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[], series=[_series("scalar")])
    )
    for t in range(1000):
        clock["now"] = float(t)
        buffer.ingest({"t": float(t)})

    thinned = buffer.get_series("p/s", max_points=100)
    assert len(thinned) <= 100, "thinning must respect max_points"
    assert thinned[-1][0] == 999.0, "the newest sample must be kept"
    assert thinned == sorted(thinned), "samples must stay oldest-first"


def test_get_series_since_returns_only_newer_samples(monkeypatch) -> None:
    """``since`` slices to samples strictly newer than the given time.

    The frontend keeps its own rolling buffer and passes its previous
    poll's ``now``, so each /api/state poll transfers a small delta
    instead of the full window.
    """
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[], series=[_series("scalar")])
    )
    for t in range(10):
        clock["now"] = float(t)
        buffer.ingest({"t": float(t)})

    delta = buffer.get_series("p/s", since=6.0)
    assert [t for t, _ in delta] == [
        7.0,
        8.0,
        9.0,
    ], "only samples strictly newer than `since` must be returned"
    assert (
        buffer.get_series("p/s", since=9.0) == []
    ), "no new samples -> an empty delta"


def test_get_hz_prefers_env_arrival_counts(monkeypatch) -> None:
    """Arrival-count deltas beat sample counting for the measured rate.

    The env's freshness protocol delivers at most one sample per poll, so
    two publishes landing in one poll gap coalesce and sample counting
    undercounts (issue #107 at 100 Hz: a bursty 100 Hz topic read ~60 Hz).
    The env-side cumulative counts recover the true rate.
    """
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[], series=[_series("scalar")])
    )
    # 4 s of polls at 10 Hz: the topic publishes at 100 Hz (counts advance
    # by 10 per poll) but every poll delivers only one fresh sample.
    for i in range(40):
        clock["now"] = i * 0.1
        buffer.ingest({"t": 0.5}, new_topics={"t"}, counts={"t": 10 * i})

    assert buffer.get_hz("p/s") == pytest.approx(
        100.0
    ), "the measured rate must come from count deltas, not poll counting"


def test_get_hz_counts_decay_to_zero_for_a_quiet_topic(monkeypatch) -> None:
    """A topic whose count stops advancing must read 0 Hz."""
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[], series=[_series("scalar")])
    )
    for i in range(40):
        clock["now"] = i * 0.1
        # The publisher dies at t=2: the cumulative count freezes.
        count = 10 * min(i, 20)
        buffer.ingest({"t": 0.5}, new_topics={"t"}, counts={"t": count})

    assert buffer.get_hz("p/s", window_s=1.5) == pytest.approx(
        0.0
    ), "a frozen arrival count must read as a dead topic"


def test_get_hz_measures_past_a_counter_rewind(monkeypatch) -> None:
    """A counter rewind must never read as a negative rate.

    The env keeps the counters monotonic across episode resets, but a
    restarted env starts from zero; the viewer must then measure only the
    monotonic tail instead of subtracting across the rewind.
    """
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[], series=[_series("scalar")])
    )
    for i in range(40):
        clock["now"] = i * 0.1
        # 100 Hz worth of arrivals, with the counter rewinding at i=20.
        count = 10 * i if i < 20 else 10 * (i - 20)
        buffer.ingest({"t": 0.5}, new_topics={"t"}, counts={"t": count})

    assert buffer.get_hz("p/s") == pytest.approx(
        100.0
    ), "the monotonic tail after the rewind must set the rate"


def test_get_hz_without_counts_falls_back_to_samples(monkeypatch) -> None:
    """Without env counts the rate comes from sample arrivals (old path)."""
    clock = {"now": 0.0}
    monkeypatch.setattr(streams_mod, "perf_counter", lambda: clock["now"])
    buffer = TopicStreamBuffer(
        stream_config=StreamConfig(streams=[], series=[_series("scalar")])
    )
    for i in range(21):
        clock["now"] = i * 0.05
        buffer.ingest({"t": 0.5})

    assert buffer.get_hz("p/s") == pytest.approx(
        20.0
    ), "sample-based measurement must survive as the fallback"


def test_next_jpeg_serves_each_new_frame_encoded_once(monkeypatch) -> None:
    """One ingested frame -> one encode, shared by all stream clients.

    The MJPEG loop must not re-encode an unchanged frame on a timer: with
    the page open that burned ~120 encodes/s for 10 Hz sources, starving
    the pull loop that feeds the buffer (issue #107).
    """
    buffer = _image_buffer()
    encodes = []
    real_imencode = streams_mod.cv2.imencode

    def counting_imencode(ext, frame):
        encodes.append(ext)
        return real_imencode(ext, frame)

    monkeypatch.setattr(streams_mod.cv2, "imencode", counting_imencode)

    buffer.ingest({"/t": _frame(1)})
    first = buffer.next_jpeg("s", last_seq=0, timeout_s=1.0)
    assert first is not None, "a new frame must be served"
    seq, jpg = first
    assert jpg[:2] == b"\xff\xd8", "payload must be JPEG bytes"

    second = buffer.next_jpeg("s", last_seq=0, timeout_s=1.0)
    assert second is not None, "a second client must be served"
    assert second[0] == seq, "a second client must see the same cached frame"
    assert len(encodes) == 1, "an unchanged frame must not be re-encoded"

    buffer.ingest({"/t": _frame(2)})
    third = buffer.next_jpeg("s", last_seq=seq, timeout_s=1.0)
    assert third is not None, "a newer frame must be served"
    assert third[0] > seq, "the newer frame must carry a newer seq"
    assert len(encodes) == 2, "a new frame must be encoded exactly once"


def _first_serve(buffer: TopicStreamBuffer) -> int:
    """Serve the first frame of stream ``s`` and return its seq."""
    served = buffer.next_jpeg("s", last_seq=0, timeout_s=1.0)
    assert served is not None, "the first frame must be served"
    return served[0]


def test_next_jpeg_times_out_without_a_new_frame() -> None:
    """With no newer frame, next_jpeg returns None after the timeout."""
    buffer = _image_buffer()
    buffer.ingest({"/t": _frame()})
    seq = _first_serve(buffer)

    assert (
        buffer.next_jpeg("s", last_seq=seq, timeout_s=0.05) is None
    ), "without a newer frame the call must time out to None"


def test_next_jpeg_wakes_on_ingest_from_another_thread() -> None:
    """A blocked client is woken promptly when a new frame arrives."""
    buffer = _image_buffer()
    buffer.ingest({"/t": _frame(1)})
    seq = _first_serve(buffer)
    result = []

    def wait() -> None:
        result.append(buffer.next_jpeg("s", last_seq=seq, timeout_s=5.0))

    thread = threading.Thread(target=wait)
    thread.start()
    buffer.ingest({"/t": _frame(2)})
    thread.join(timeout=1.0)

    assert not thread.is_alive(), "ingest must wake a waiting client"
    assert result[0] is not None, "the woken client must be served"
    assert (
        result[0][0] > seq
    ), "the woken client must receive the newly ingested frame"


def test_has_frame_flips_on_first_ingest() -> None:
    """has_frame is False before the first frame and True after."""
    buffer = _image_buffer()
    assert not buffer.has_frame("s"), "no frame ingested yet"
    buffer.ingest({"/t": _frame()})
    assert buffer.has_frame("s"), "the ingested frame must be visible"


def test_mjpeg_generator_yields_new_frames_and_exits_on_stop() -> None:
    """The MJPEG loop serves each new frame once and ends on stop().

    A regression that forgot to advance the client's seq would re-serve
    the same frame forever; one that ignored ``stopping`` would leak the
    serving thread on shutdown.
    """
    # viewer.app builds a Flask app and pins XLA env defaults at import,
    # which the streams tests must not pay at collection time.
    from flowgames.viewer.app import _mjpeg_generator  # noqa: PLC0415

    buffer = _image_buffer()
    generator = _mjpeg_generator(buffer, "s")

    buffer.ingest({"/t": _frame(0)})
    first = next(generator)
    buffer.ingest({"/t": _frame(200)})
    second = next(generator)
    assert first.startswith(b"--frame"), "parts must carry the boundary"
    assert second != first, "a new frame must be served, not a re-yield"

    buffer.stop()
    assert next(generator, None) is None, "the stream must end on stop()"


def test_stop_wakes_waiting_clients() -> None:
    """stop() unblocks waiting clients so serving threads can exit."""
    buffer = _image_buffer()
    buffer.ingest({"/t": _frame()})
    seq = _first_serve(buffer)
    result = []

    def wait() -> None:
        result.append(buffer.next_jpeg("s", last_seq=seq, timeout_s=30.0))

    thread = threading.Thread(target=wait)
    thread.start()
    buffer.stop()
    thread.join(timeout=1.0)

    assert not thread.is_alive(), "stop() must wake waiting clients"
    assert result[0] is None, "a stopped buffer must serve nothing"
    assert buffer.stopping, "stop() must latch the stopping flag"

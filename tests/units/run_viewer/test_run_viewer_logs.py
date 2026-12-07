"""Reading a run's log: episode series, step series, messages and the cache."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from flowgames.run_viewer.logs import (
    RunIndex,
    group_keys,
    parse_chunk,
    split_key,
    step_keys,
)

from .support import episode_metric, message, metric, run_lines, write_lines


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("foil/measured_position_3", ("foil/measured_position", 3)),
        ("agent0/reward", ("agent0/reward", None)),
        (
            "environment/transport/foil.command->foil.on_cmd/queue_depth",
            ("environment/transport/queue_depth", "foil.command->foil.on_cmd"),
        ),
        ("memory/propellers_rss_b", ("memory/rss_b", "propellers")),
        ("parameters/action_7", ("parameters/action", 7)),
    ],
)
def test_split_key_names_the_chart_and_its_line(key, expected) -> None:
    """Indexed keys, transport channels and memory processes share a chart."""
    assert split_key(key) == expected, f"{key} should split into {expected}"


def test_group_keys_puts_lines_on_one_chart_in_order() -> None:
    """Indices sort numerically; known charts come first."""
    groups = group_keys(
        ["foil/x_10", "foil/x_2", "agent0/reward", "agent0/zeta", "foil/x_1"]
    )
    assert [g["group"] for g in groups] == [
        "agent0/reward",
        "agent0/zeta",
        "foil/x",
    ], "agent0/reward is a priority chart; the rest follow by name"
    assert groups[2]["components"] == [1, 2, 10], "Indices sort as numbers"
    assert groups[2]["keys"] == [
        "foil/x_1",
        "foil/x_2",
        "foil/x_10",
    ], "Each line keeps the key it was logged under"


def test_a_vector_named_like_a_scalar_gets_one_chart_per_key() -> None:
    """A scalar ``x`` and indexed ``x_0`` never mix on one chart."""
    groups = group_keys(["a/x_0", "a/x", "a/x_1"])
    assert sorted(g["group"] for g in groups) == [
        "a/x",
        "a/x_0",
        "a/x_1",
    ], "Each key is alone on its chart"
    assert all(g["components"] is None for g in groups), "No chart has lines"


def test_parse_keeps_every_episode_metric_on_its_time() -> None:
    """Foil and propeller metrics are kept, not only the four first sections."""
    parsed = parse_chunk(
        "\n".join(
            [
                episode_metric(
                    3, "foil", 0.5, {"foil/wall_correction_deg": 1.0}
                ),
                episode_metric(
                    3, "propellers", 1.5, {"propellers/measured_speed_1": 0.0}
                ),
                episode_metric(3, "foil", 2.0, {"foil/flag": True}),
            ]
        ).encode()
    )
    t, v = parsed.series[("foil/wall_correction_deg", 3)]
    assert (t.tolist(), v.tolist()) == ([0.5], [1.0]), "Kept on episode time"
    assert (
        "propellers/measured_speed_1",
        3,
    ) in parsed.series, "Propeller speeds are kept"
    assert ("foil/flag", 3) not in parsed.series, "Booleans are not numbers"
    assert parsed.durations == {3: 2.0}, "An episode lasts to its latest time"


@pytest.mark.parametrize(
    ("scope", "origin"),
    [
        ("flowgames.summary.environment", "summary"),
        ("flowgames.experiments.open_loop_optimization", "experiments"),
        ("flowgames.experiments.open_loop_optimization.ldmax", "experiments"),
        ("flowgames.transport.environment", "transport"),
    ],
)
def test_parse_keeps_metrics_outside_episodes_in_order(scope, origin) -> None:
    """Summary, search and transport metrics become step series."""
    parsed = parse_chunk(
        "\n".join(metric(scope, {"k/v": float(i)}) for i in range(3)).encode()
    )
    assert parsed.steps == {
        "k/v": [0.0, 1.0, 2.0]
    }, "Values in the order logged"
    assert parsed.origins == {"k/v": origin}, f"{scope} logs per {origin}"


def test_parse_counts_warnings_by_message_and_skips_info() -> None:
    """Varying numbers merge messages; a motor's ID keeps them apart."""
    parsed = parse_chunk(
        "\n".join(
            [
                message("flowgames.episode0.p", 30, "motor 22 at 0.0 RPM"),
                message("flowgames.episode4.p", 30, "motor 22 at 12.5 RPM"),
                message("flowgames.summary.p", 30, "motor 19 at 1.0 RPM"),
                message("flowgames.episode1.p", 20, "motor 22 at 0.0 RPM"),
                message(
                    "flowgames.episode1.p",
                    40,
                    "\x1b[31mfailed 1000 times\x1b[0m",
                ),
            ]
        ).encode()
    )
    by_template = {t: e for (_, t), e in parsed.messages.items()}
    motor22 = by_template["motor 22 at # RPM"]
    assert (motor22["count"], motor22["first"], motor22["last"]) == (
        2,
        0,
        4,
    ), "Two warnings of motor 22, in episodes 0 to 4; the info line is skipped"
    assert (
        by_template["motor 19 at # RPM"]["first"] is None
    ), "A warning outside episodes has no episode"
    assert by_template["failed # times"]["level"] == 40, "Errors are kept too"
    assert (
        by_template["failed # times"]["example"] == "failed 1000 times"
    ), "Colour codes are stripped"


def test_index_reads_a_growing_log_where_it_stopped(tmp_path: Path) -> None:
    """A second read adds only what the log gained."""
    log = tmp_path / "log.jsonl"
    write_lines(log, [episode_metric(0, "foil", 0.0, {"foil/a": 1.0})])
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    write_lines(log, [episode_metric(0, "foil", 1.0, {"foil/a": 2.0})])
    log.open("a").write('{"kind": "metric", "partial')  # no newline yet
    index.read()
    series, _, _, durations = index.snapshot()
    t, v = series["foil/a"][0]
    assert (t.tolist(), v.tolist()) == (
        [0.0, 1.0],
        [1.0, 2.0],
    ), "Both lines are read once, the partial line not yet"
    assert durations == {0: 1.0}, "The episode grew to 1 s"


def test_a_line_still_being_written_starts_no_new_read(tmp_path: Path) -> None:
    """A log ending in a partial line, as a running run's does, is read once.

    Asking again, as the page does every few seconds, starts no reader until
    the log grows.
    """
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    log.open("a").write('{"kind": "metric", "partial')
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    index.refresh()
    assert index.reader is None, "Nothing new: no reader"
    write_lines(log, ['", "x": 1}'])
    index.refresh()
    assert index.reader is not None, "The log grew: a reader starts"
    index.reader.join(timeout=10)


def test_the_cache_is_written_at_most_every_30_s(tmp_path: Path) -> None:
    """A growing log is not written out again on every read."""
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    saved = index.saved_at
    write_lines(log, [episode_metric(5, "foil", 0.0, {"foil/a": 1.0})])
    index.read()
    assert index.saved_at == saved, "The second read within 30 s keeps it"
    assert index.offset == log.stat().st_size, "The new line was still read"


def test_index_resumes_from_its_cache(tmp_path: Path) -> None:
    """A new index over the same log starts from the saved state."""
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    first = RunIndex(log, tmp_path / "cache")
    first.read()
    second = RunIndex(log, tmp_path / "cache")
    second.load_cache()
    assert second.offset == log.stat().st_size, "Reading resumes at the end"
    assert (
        second.meta()["episodes"] == first.meta()["episodes"]
    ), "The cached episodes match the read ones"


@pytest.mark.parametrize("bad", ["broken", "other log", "longer than log"])
def test_index_ignores_a_cache_that_does_not_match(tmp_path: Path, bad) -> None:
    """A broken cache, another log's or a replaced log's: read again."""
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    cache = index.cache_path()
    if bad == "broken":
        cache.write_bytes(b"not a pickle")
    elif bad == "other log":
        data = pickle.loads(cache.read_bytes())
        cache.write_bytes(pickle.dumps(data | {"log": str(tmp_path / "other")}))
    else:
        log.write_text("")
    fresh = RunIndex(log, tmp_path / "cache")
    fresh.load_cache()
    assert fresh.offset == 0, f"A {bad} cache is not used"


def test_index_starts_again_when_the_log_is_replaced(tmp_path: Path) -> None:
    """A shorter log than what was read is a new log."""
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    log.write_text(episode_metric(0, "foil", 0.0, {"foil/new": 1.0}) + "\n")
    index.read()
    series, steps, _, _ = index.snapshot()
    assert list(series) == ["foil/new"], "Only the new log's metric remains"
    assert steps == {}, "The old log's step series are gone"


def test_refresh_reads_in_the_background(tmp_path: Path) -> None:
    """Refresh starts a reader once; nothing new starts none."""
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    index = RunIndex(log, tmp_path / "cache")
    index.refresh()
    assert index.reader is not None, "A log with unread lines starts a reader"
    index.reader.join(timeout=10)
    reader = index.reader
    index.refresh()
    assert index.reader is reader, "A fully read log starts no new reader"
    assert not index.reading, "The reader finished"


def test_meta_lists_episodes_sections_and_timings(tmp_path: Path) -> None:
    """Scores per episode, every section with data, and the durations."""
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    meta = index.meta()
    assert [(e["episode"], e["score"]) for e in meta["episodes"]] == [
        (0, 1.5),
        (1, 3.0),
    ], "Each episode has its score"
    assert [s["key"] for s in meta["sections"]] == [
        "agent0",
        "loadcell",
        "foil",
        "propellers",
        "@episode",
        "@trial",
        "@transport",
    ], "Known sections in page order, then the step sections"
    assert meta["summary"] == {
        "timing/env_reset_s": [60.0, 60.0]
    }, "Only durations go to the timing table"
    assert meta["messages"] == 2, "Two warnings were logged"
    assert meta["progress"] == pytest.approx(1.0), "The whole log is read"


def test_unknown_prefixes_get_their_own_section_by_name(tmp_path: Path) -> None:
    """A namespace the viewer does not know is still shown."""
    log = tmp_path / "log.jsonl"
    write_lines(
        log,
        [
            episode_metric(0, "x", 0.0, {"zeta/a": 1.0}),
            episode_metric(0, "x", 0.0, {"beta/a": 1.0}),
            episode_metric(0, "x", 0.0, {"agent0/reward": 1.0}),
        ],
    )
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    assert [(s["key"], s["title"]) for s in index.sections()] == [
        ("agent0", "Agent"),
        ("beta", "beta"),
        ("zeta", "zeta"),
    ], "Unknown namespaces follow the known ones, by name"


def test_step_keys_leave_the_score_and_durations_out() -> None:
    """The score and per-episode durations are drawn elsewhere."""
    origins = {
        "agent0/score": "summary",
        "timing/env_reset_s": "summary",
        "timing/gc_reset_collected_objects": "summary",
        "memory/foil_rss_b": "summary",
        "scores/drag_mn": "experiments",
    }
    assert sorted(step_keys(origins, "summary")) == [
        "memory/foil_rss_b",
        "timing/gc_reset_collected_objects",
    ], "Counts under timing/ are not durations and keep their chart"


def test_messages_merge_across_reads(tmp_path: Path) -> None:
    """Counts and episode ranges add up over incremental reads."""
    log = tmp_path / "log.jsonl"
    write_lines(log, [message("flowgames.episode2.p", 30, "lost")])
    index = RunIndex(log, tmp_path / "cache")
    index.read()
    write_lines(
        log,
        [
            message("flowgames.episode7.p", 30, "lost"),
            message("flowgames.summary.p", 40, "broken"),
        ],
    )
    index.read()
    messages = index.messages()
    assert [(m["template"], m["count"]) for m in messages] == [
        ("broken", 1),
        ("lost", 2),
    ], "Errors first, then warnings, with their counts"
    assert (messages[1]["first"], messages[1]["last"]) == (
        2,
        7,
    ), "The episode range spans both reads"
    assert index.meta()["messages"] == 3, "Three messages in all"

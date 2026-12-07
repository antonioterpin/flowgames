"""The run viewer's HTTP server: the page, the JSON API, media and trials."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from flowgames.run_viewer import server as viewer
from flowgames.run_viewer.server import (
    ViewerServer,
    byte_range,
    links,
    machine_addresses,
    parse_args,
    run_media,
    run_settings,
    run_trials,
)


@pytest.fixture
def serve(tmp_path: Path) -> Iterator[Callable[..., Any]]:
    """Start a viewer over ``tmp_path/results``; returns a GET helper.

    The helper returns ``(status, headers, body)``, with JSON bodies decoded.
    """
    (tmp_path / "results").mkdir(exist_ok=True)
    server = ViewerServer(
        ("127.0.0.1", 0), tmp_path / "results", tmp_path / "cache"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def get(
        path: str, headers: dict[str, str] | None = None
    ) -> tuple[int, Any, Any]:
        request = Request(base + path, headers=headers or {})
        try:
            with urlopen(request, timeout=10) as response:
                status, info, body = (
                    response.status,
                    response.headers,
                    response.read(),
                )
        except HTTPError as error:
            status, info, body = error.code, error.headers, error.read()
        if info.get("Content-Type", "").startswith("application/json"):
            body = json.loads(body)
        return status, info, body

    yield get
    server.shutdown()
    server.server_close()


def _meta(get: Callable[..., Any], run: str) -> dict[str, Any]:
    """The run's meta once its log is fully read."""
    for _ in range(200):
        status, _, meta = get(f"/api/run/{run}")
        assert status == 200, f"The run opens: {meta}"
        if not meta["reading"] and meta["progress"] >= 1.0:
            return meta
        threading.Event().wait(0.02)
    raise AssertionError("The log was not read in time")


def test_the_page_is_served(serve) -> None:
    """The page ships with the package."""
    status, info, body = serve("/")
    assert status == 200, "The page opens"
    assert info["Content-Type"].startswith("text/html"), "As HTML"
    assert b"FlowGames Runs" in body, "It is the viewer's page"


def test_runs_lists_nested_run_folders(serve, make_run) -> None:
    """Runs two folders deep, as a baseline run's steps, are found."""
    make_run("foil_control/run_a")
    make_run("NOV_9_BIG_RUN/1_rl_drag_min")
    status, _, runs = serve("/api/runs")
    assert status == 200, "The list opens"
    assert sorted((r["experiment"], r["name"]) for r in runs) == [
        ("NOV_9_BIG_RUN", "1_rl_drag_min"),
        ("foil_control", "run_a"),
    ], "Both runs, with their experiment"


def test_meta_lists_every_section_in_page_order(serve, make_run) -> None:
    """Metrics, camera, trials and messages each get their section."""
    make_run(images=2, trials=2)
    meta = _meta(serve, "foil_control/run_a")
    assert [s["key"] for s in meta["sections"]] == [
        "agent0",
        "@trials",
        "@camera",
        "@episode",
        "@trial",
        "loadcell",
        "foil",
        "propellers",
        "@log",
        "@transport",
    ], "Agent, trials, camera and the per-episode charts lead"
    assert meta["id"] == "foil_control/run_a", "The run's id"


def test_meta_leaves_out_what_the_run_lacks(serve, make_run) -> None:
    """No media, trials or messages: no such sections."""
    make_run(lines=[])
    meta = _meta(serve, "foil_control/run_a")
    assert meta["sections"] == [], "An empty log has no sections"


def test_view_returns_a_sections_panels(serve, make_run) -> None:
    """The view endpoint bins a section."""
    make_run()
    _meta(serve, "foil_control/run_a")
    status, _, view = serve("/api/run/foil_control/run_a/view?section=@episode")
    assert status == 200, "The view opens"
    assert view["x"] == "episode", "Per episode"


def test_messages_are_served_most_severe_first(serve, make_run) -> None:
    """Both propeller warnings merge into one message."""
    make_run()
    _meta(serve, "foil_control/run_a")
    _, _, body = serve("/api/run/foil_control/run_a/messages")
    (entry,) = body["messages"]
    assert (entry["count"], entry["first"], entry["last"]) == (
        2,
        0,
        1,
    ), "Two speed warnings, in episodes 0 and 1"


def test_media_lists_images_and_videos_by_episode(serve, make_run) -> None:
    """Files named by episode, per camera."""
    make_run(images=2, videos=1)
    _, _, body = serve("/api/run/foil_control/run_a/media")
    (camera,) = body["cameras"]
    assert camera["name"] == "network_camera", "One camera"
    assert camera["images"] == {
        "0": "images/network_camera/0000.jpg",
        "1": "images/network_camera/0001.jpg",
    }, "Images by episode"
    assert camera["videos"] == {"0": "videos/network_camera/0000.mp4"}, "Videos"


def test_media_skips_files_not_named_by_episode(make_run) -> None:
    """Other files in a media folder are not episodes."""
    folder = make_run(images=1)
    (folder / "images" / "network_camera" / "notes.jpg").write_bytes(b"x")
    (folder / "images" / "network_camera" / "0005.txt").write_bytes(b"x")
    (camera,) = run_media(folder)
    assert list(camera["images"]) == ["0"], "Only 0000.jpg is an episode"


def test_a_video_is_served_whole_or_by_range(serve, make_run) -> None:
    """Players seek with ranges; a whole file goes with a plain GET."""
    make_run(videos=1)
    path = "/api/run/foil_control/run_a/file?path=" + quote(
        "videos/network_camera/0000.mp4"
    )
    status, info, body = serve(path)
    assert (status, len(body)) == (200, 1024), "The whole file"
    assert info["Content-Type"] == "video/mp4", "As a video"
    status, info, body = serve(path, {"Range": "bytes=10-19"})
    assert status == 206, "Partial content"
    assert body == bytes(range(10, 20)), "Bytes 10 to 19"
    assert info["Content-Range"] == "bytes 10-19/1024", "The range sent"
    status, info, _ = serve(path, {"Range": "bytes=5000-"})
    assert status == 416, "A range past the end"
    assert info["Content-Range"] == "bytes */1024", "With the file's size"


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "log.jsonl",
        ".hydra/config.yaml",
        "images/none.jpg",
    ],
)
def test_only_media_and_artifacts_are_served(serve, make_run, path) -> None:
    """Nothing outside the run's media and artifacts folders."""
    folder = make_run(images=1)
    (folder / ".hydra").mkdir()
    (folder / ".hydra" / "config.yaml").write_text("mode: drag_min\n")
    status, _, body = serve(
        f"/api/run/foil_control/run_a/file?path={quote(path)}"
    )
    assert status == 404, f"{path} is not served: {body}"


def test_trials_are_served_in_trial_order(serve, make_run) -> None:
    """Trial 10 follows trial 9."""
    make_run(trials=10)
    _, _, body = serve("/api/run/foil_control/run_a/trials")
    trials = body["trials"]
    assert [t["trial"] for t in trials] == list(range(1, 11)), "In trial order"
    assert trials[0]["params"] == {
        "action_1": 0.1,
        "action_2": -0.1,
    }, "Controls kept"
    assert trials[0]["acquisition"] == "mean_reward", "How it was proposed"


def test_trials_skip_files_that_are_not_trials(make_run) -> None:
    """Broken JSON, lists and records without scores are skipped."""
    folder = make_run(trials=1)
    artifacts = folder / "artifacts"
    (artifacts / "broken.json").write_text("{")
    (artifacts / "list.json").write_text("[]")
    (artifacts / "noscores.json").write_text(json.dumps({"params": {}}))
    (artifacts / "named.json").write_text(
        json.dumps({"params": {"a": 1, "b": "x"}, "scores": {"s": 2.0}})
    )
    trials = run_trials(folder)
    assert [t["name"] for t in trials] == [
        "trial_1",
        "named",
    ], "Only real trials; one without a number last"
    assert trials[1]["params"] == {"a": 1}, "Only numeric controls"


@pytest.mark.parametrize(
    "path", ["/api/run/nowhere", "/api/run/../../x", "/nothing"]
)
def test_unknown_paths_are_not_found(serve, path) -> None:
    """Unknown runs and pages answer 404."""
    status, _, body = serve(path)
    assert status == 404, f"{path}: {body}"


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("bytes=0-9", (0, 9)),
        ("bytes=90-", (90, 99)),
        ("bytes=-10", (90, 99)),
        ("bytes=-1000", (0, 99)),
        ("bytes=95-1000", (95, 99)),
        ("bytes=100-", None),
        ("bytes=9-3", None),
        ("bytes=-0", None),
        ("bytes=-", None),
        ("bytes=0-1,5-6", None),
        ("items=0-9", None),
    ],
)
def test_byte_range_reads_single_ranges(header, expected) -> None:
    """Single ranges within a 100-byte file; others are refused."""
    assert byte_range(header, 100) == expected, f"{header} -> {expected}"


def test_run_settings_read_hydras_config(tmp_path: Path) -> None:
    """Agent, objective and flow settings, if the config is there."""
    assert run_settings(tmp_path) == {}, "No config, no settings"
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra" / "config.yaml").write_text(
        "agent: {type: ldmax_analysis, objective: drag_min, budget: 30,\n"
        "  max_episodes: '${.budget}'}\n"
        "mode: drag_min\npropellers: {prop_speeds_rpm: [-300.0, 300.0]}\n"
    )
    settings = run_settings(tmp_path)
    assert (
        settings["agent"],
        settings["objective"],
        settings["episodes_planned"],
    ) == (
        "ldmax_analysis",
        "drag_min",
        30,
    ), "A search's budget is its planned episodes"
    assert settings["prop_speeds_rpm"] == [-300.0, 300.0], "Propeller speeds"
    (tmp_path / ".hydra" / "config.yaml").write_text(": : :")
    assert run_settings(tmp_path) == {}, "A broken config gives no settings"


def test_machine_addresses_list_reachable_ones_tailscale_first(
    monkeypatch,
) -> None:
    """Loopback and container bridges are left out."""
    out = (
        "1: lo    inet 127.0.0.1/8 scope host lo\n"
        "3: eno1    inet 10.5.184.121/22 brd 10.5.187.255 scope global eno1\n"
        "4: docker0    inet 172.17.0.1/16 scope global docker0\n"
        "5: tailscale0    inet 100.93.224.45/32 scope global tailscale0\n"
        "6: short\n"
    )
    monkeypatch.setattr(
        viewer.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out),
    )
    assert machine_addresses() == [
        ("100.93.224.45", "Tailscale"),
        ("10.5.184.121", "local network, eno1"),
    ], "Tailscale first, then the local network"


def test_machine_addresses_without_ip_is_empty(monkeypatch) -> None:
    """No ``ip`` command: no addresses."""

    def missing(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("ip")

    monkeypatch.setattr(viewer.subprocess, "run", missing)
    assert machine_addresses() == [], "Nothing to list"


def test_links_follow_the_listen_address(monkeypatch) -> None:
    """Every address, this machine only, or one address."""
    monkeypatch.setattr(
        viewer, "machine_addresses", lambda: [("100.1.2.3", "Tailscale")]
    )
    assert links("0.0.0.0", 8790) == [
        "http://100.1.2.3:8790   (Tailscale)",
        "http://127.0.0.1:8790   (this machine)",
    ], "Every address"
    assert "this machine only" in links("127.0.0.1", 8790)[0], "Loopback"
    assert links("100.1.2.3", 1) == ["http://100.1.2.3:1"], "One address"


def test_parse_args_defaults_and_options(tmp_path: Path) -> None:
    """Defaults listen on this machine only."""
    args = parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 8790), "Loopback, port 8790"
    args = parse_args(
        ["--results", str(tmp_path), "--cache", str(tmp_path / "c")]
    )
    assert (args.results, args.cache) == (tmp_path, tmp_path / "c"), "Options"


def test_the_package_runs_as_a_module(monkeypatch, capsys) -> None:
    """``python -m flowgames.run_viewer`` reads the same command line."""
    monkeypatch.setattr(sys, "argv", ["run_viewer", "--help"])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_module("flowgames.run_viewer", run_name="__main__")
    assert "--results" in capsys.readouterr().out, "The viewer's options"


def test_main_refuses_a_missing_results_folder(tmp_path: Path) -> None:
    """A wrong ``--results`` stops before listening."""
    with pytest.raises(SystemExit, match="No results folder"):
        viewer.main(["--results", str(tmp_path / "missing")])


def test_main_serves_until_interrupted(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """It prints the links, serves, and stops cleanly on Ctrl-C."""

    def interrupted(self: ViewerServer) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ViewerServer, "serve_forever", interrupted)
    viewer.main(["--results", str(tmp_path), "--port", "0"])
    out = capsys.readouterr().out
    assert "Run viewer over" in out, f"The links are printed: {out}"
    assert "Stopped." in out, f"Ctrl-C stops it cleanly: {out}"

r"""HTTP server of the run viewer: the page, and a JSON API over run folders.

Every folder under the results directory that holds a ``log.jsonl`` is a run.
Besides its metrics, a run's camera images and videos (``images/`` and
``videos/``, one file per episode) and its search trials (``artifacts/``) are
served.

.. code-block:: console

    $ uv run flowgames-run-viewer --results results/experiments

It prints the links to open; see ``docs/guides/run-viewer.md``.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import mimetypes
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, unquote, urlparse

from flowgames.run_viewer.logs import RunIndex, is_number
from flowgames.run_viewer.views import section_view

try:
    import yaml
except ImportError:  # the page still works, without the run's settings
    yaml = None

DEFAULT_PORT = 8790
DEFAULT_CACHE = Path.home() / ".cache" / "flowgames" / "run_viewer"
# Media folders of a run and the files they hold, one per episode.
MEDIA = {
    "images": (".jpg", ".jpeg", ".png", ".webp"),
    "videos": (".mp4", ".webm", ".mov"),
}
# Folders of a run whose files the page may fetch.
SERVED_FOLDERS = (*MEDIA, "artifacts")
TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")
# Container and VM bridges: addresses no other machine can open.
VIRTUAL_INTERFACES = ("docker", "br-", "veth", "virbr", "lxc")
_RANGE = re.compile(r"\s*bytes=(\d*)-(\d*)\s*")
_TRAILING_NUMBER = re.compile(r"(\d+)$")
_SUFFIXES = ("/view", "/media", "/trials", "/messages", "/file")
_STREAM_BYTES = 1 << 20


def run_settings(folder: Path) -> dict[str, Any]:
    """The run's main settings from Hydra's saved config, if readable.

    Args:
        folder: The run's folder.

    Returns:
        Agent, mode, episode and flow settings; empty without the config.
    """
    path = folder / ".hydra" / "config.yaml"
    if yaml is None or not path.is_file():
        return {}
    try:
        config = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}
    agent = config.get("agent") or {}
    propellers = config.get("propellers") or {}
    # A search's max_episodes is saved unresolved (${.budget}): its budget.
    planned = next(
        (
            v
            for v in (agent.get("max_episodes"), agent.get("budget"))
            if isinstance(v, int) and not isinstance(v, bool)
        ),
        None,
    )
    return {
        "agent": agent.get("type"),
        "objective": agent.get("objective"),
        "episodes_planned": planned,
        "mode": config.get("mode"),
        "steps_per_episode": config.get("max_steps_per_episode"),
        "reset_settle_s": config.get("reset_settle_s"),
        "prop_speeds_rpm": propellers.get("prop_speeds_rpm"),
    }


def run_media(folder: Path) -> list[dict[str, Any]]:
    """The run's camera images and videos, by camera and episode.

    Files are named by episode (``videos/network_camera/0019.mp4``).

    Args:
        folder: The run's folder.

    Returns:
        One ``{"name", "images", "videos"}`` per camera; ``images`` and
        ``videos`` map an episode to the file's path in the run's folder.
    """
    cameras: dict[str, dict[str, Any]] = {}
    for kind, suffixes in MEDIA.items():
        base = folder / kind
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            if not path.stem.isdigit():
                continue
            camera = path.parent.relative_to(base).as_posix()
            entry = cameras.setdefault(
                camera, {"name": camera, "images": {}, "videos": {}}
            )
            entry[kind][str(int(path.stem))] = path.relative_to(
                folder
            ).as_posix()
    return [cameras[c] for c in sorted(cameras)]


def run_trials(folder: Path) -> list[dict[str, Any]]:
    """The run's search trials: their controls and scores.

    Args:
        folder: The run's folder.

    Returns:
        One ``{"trial", "name", "acquisition", "params", "scores"}`` per
        ``artifacts/*.json`` with numeric ``params`` and ``scores``, in
        trial order.
    """
    out = []
    for path in sorted((folder / "artifacts").glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        params, scores = data.get("params"), data.get("scores")
        if not isinstance(params, dict) or not isinstance(scores, dict):
            continue
        number = _TRAILING_NUMBER.search(path.stem)
        extra = data.get("extra")
        if not isinstance(extra, dict):
            extra = {}
        out.append(
            {
                "trial": int(number.group(1)) if number else None,
                "name": path.stem,
                "acquisition": extra.get("acquisition_mode"),
                "params": {k: v for k, v in params.items() if is_number(v)},
                "scores": {k: v for k, v in scores.items() if is_number(v)},
            }
        )
    out.sort(key=lambda t: (t["trial"] is None, t["trial"] or 0, t["name"]))
    return out


def byte_range(header: str, size: int) -> tuple[int, int] | None:
    """The first and last byte a ``Range`` header asks for.

    Args:
        header: The header's value, a single ``bytes=`` range.
        size: The file's size in bytes.

    Returns:
        Inclusive ``(first, last)`` within the file, or None for a range the
        file cannot satisfy or a header this server does not read.
    """
    match = _RANGE.fullmatch(header)
    if match is None or size == 0:
        return None
    first, last = match.groups()
    if not first:
        if not last or int(last) == 0:
            return None
        return max(0, size - int(last)), size - 1
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    if start >= size or end < start:
        return None
    return start, end


class ViewerServer(ThreadingHTTPServer):
    """An HTTP server over one results folder, with each run's read log."""

    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], root: Path, cache_dir: Path
    ) -> None:
        """Serve the runs under ``root``.

        Args:
            address: ``(host, port)`` to listen on; port 0 picks a free one.
            root: Folder holding ``<experiment>/<run>/log.jsonl``.
            cache_dir: Folder for the read cache of each log.
        """
        super().__init__(address, Viewer)
        self.root = root.resolve()
        self.cache_dir = cache_dir
        self._indexes: dict[Path, RunIndex] = {}
        self._lock = threading.Lock()

    def index(self, log: Path) -> RunIndex:
        """The read state of a log, reading what it gained since."""
        with self._lock:
            index = self._indexes.get(log)
            if index is None:
                index = RunIndex(log, self.cache_dir)
                index.load_cache()
                self._indexes[log] = index
        index.refresh()
        return index


class Viewer(BaseHTTPRequestHandler):
    """The page and its JSON API."""

    @property
    def viewer(self) -> ViewerServer:
        """The server this request came to."""
        return cast(ViewerServer, self.server)

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the console quiet: no line per request."""

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        self._send(status, body, "application/json")

    def _folder(self, run_id: str) -> Path | None:
        root = self.viewer.root
        folder = (root / unquote(run_id)).resolve()
        if root not in folder.parents or not (folder / "log.jsonl").is_file():
            return None
        return folder

    def do_GET(self) -> None:
        """Serve the page, a file of a run, or the JSON API."""
        url = urlparse(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                page = files("flowgames.run_viewer") / "static" / "index.html"
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/runs":
                self._json(self._runs())
            elif url.path.startswith("/api/run/"):
                self._run_api(url.path[len("/api/run/") :], query)
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page went away mid-answer
        except Exception as exc:  # report, keep serving
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _run_api(self, rest: str, query: dict[str, str]) -> None:
        suffix = next((s for s in _SUFFIXES if rest.endswith(s)), "")
        folder = self._folder(rest[: len(rest) - len(suffix)])
        if folder is None:
            self._json({"error": "no such run"}, 404)
            return
        if suffix == "/file":
            self._file(folder, query.get("path", ""))
            return
        if suffix == "/media":
            self._json({"cameras": run_media(folder)})
            return
        if suffix == "/trials":
            self._json({"trials": run_trials(folder)})
            return
        index = self.viewer.index(folder / "log.jsonl")
        if suffix == "/view":
            self._json(section_view(index, query))
        elif suffix == "/messages":
            self._json({"messages": index.messages()})
        else:
            self._json(self._meta(folder, index))

    def _meta(self, folder: Path, index: RunIndex) -> dict[str, Any]:
        stat = (folder / "log.jsonl").stat()
        meta = index.meta()
        extra = []
        if any(c["images"] or c["videos"] for c in run_media(folder)):
            extra.append(
                {"key": "@camera", "title": "Camera", "kind": "camera"}
            )
        if run_trials(folder):
            extra.append(
                {"key": "@trials", "title": "Trials", "kind": "trials"}
            )
        if meta["messages"]:
            extra.append(
                {"key": "@log", "title": "Warnings and errors", "kind": "log"}
            )
        meta["sections"] = _ordered(meta["sections"] + extra)
        return {
            "id": folder.relative_to(self.viewer.root).as_posix(),
            "settings": run_settings(folder),
            "size_mb": stat.st_size / 1e6,
            "modified_s_ago": time.time() - stat.st_mtime,
        } | meta

    def _file(self, folder: Path, relative: str) -> None:
        path = (folder / unquote(relative)).resolve()
        if (
            folder not in path.parents
            or path.relative_to(folder).parts[0] not in SERVED_FOLDERS
            or not path.is_file()
        ):
            self._json({"error": "no such file"}, 404)
            return
        size = path.stat().st_size
        first, last, status = 0, size - 1, 200
        header = self.headers.get("Range")
        if header:
            asked = byte_range(header, size)
            if asked is None:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            (first, last), status = asked, 206
        self.send_response(status)
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, max-age=600")
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(first)
            remaining = last - first + 1
            while remaining > 0:
                chunk = f.read(min(_STREAM_BYTES, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _runs(self) -> list[dict[str, Any]]:
        root = self.viewer.root
        runs = []
        for log in root.rglob("log.jsonl"):
            folder = log.parent
            rel = folder.relative_to(root)
            if len(rel.parts) > 3 or ".cache" in rel.parts:
                continue
            stat = log.stat()
            runs.append(
                {
                    "id": rel.as_posix(),
                    "experiment": "/".join(rel.parts[:-1]),
                    "name": rel.name or root.name,
                    "agent": run_settings(folder).get("agent"),
                    "size_mb": stat.st_size / 1e6,
                    "modified": stat.st_mtime,
                    "modified_s_ago": time.time() - stat.st_mtime,
                }
            )
        runs.sort(key=lambda r: r["modified"], reverse=True)
        return runs


# Sections in page order; metric sections not listed keep their own order
# just before the timings.
_FIRST = ("agent0", "@trials", "@camera", "@episode", "@trial")
_LAST = ("timing", "@log", "@transport")


def _ordered(sections: list[dict[str, str]]) -> list[dict[str, str]]:
    first = [s for k in _FIRST for s in sections if s["key"] == k]
    last = [s for k in _LAST for s in sections if s["key"] == k]
    middle = [s for s in sections if s["key"] not in (*_FIRST, *_LAST)]
    return first + middle + last


def machine_addresses() -> list[tuple[str, str]]:
    """This machine's IPv4 addresses other machines can reach.

    Returns:
        ``(address, where)`` pairs, e.g. ``("100.93.224.45", "Tailscale")``,
        Tailscale first; empty when ``ip`` is not available.
    """
    try:
        out = subprocess.run(
            ["ip", "-4", "-o", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.splitlines():
        # "3: eno1    inet 10.5.184.121/22 brd 10.5.187.255 scope global eno1"
        parts = line.split()
        if len(parts) < 4 or parts[2] != "inet":
            continue
        interface, address = parts[1], parts[3].split("/")[0]
        if address.startswith("127.") or interface.startswith(
            VIRTUAL_INTERFACES
        ):
            continue
        if ipaddress.ip_address(address) in TAILSCALE_NET:
            found.append((address, "Tailscale"))
        else:
            found.append((address, f"local network, {interface}"))
    return sorted(found, key=lambda pair: pair[1] != "Tailscale")


def links(host: str, port: int) -> list[str]:
    """The links to open the viewer at, one line each, for a listen address.

    Args:
        host: The address the server listens on.
        port: Its port.

    Returns:
        Lines of ``http://<address>:<port>`` and where each works from.
    """
    if host in ("0.0.0.0", ""):
        lines = [
            f"http://{a}:{port}   ({where})" for a, where in machine_addresses()
        ]
        return [*lines, f"http://127.0.0.1:{port}   (this machine)"]
    if host in ("127.0.0.1", "localhost"):
        return [
            f"http://127.0.0.1:{port}   (this machine only; from elsewhere, "
            f"tunnel the port or start with --host 0.0.0.0)"
        ]
    return [f"http://{host}:{port}"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.

    Returns:
        ``results``, ``host``, ``port`` and ``cache``.
    """
    parser = argparse.ArgumentParser(
        description="W&B-style charts of FlowGames runs' log.jsonl files."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/experiments"),
        help="Folder holding <experiment>/<run>/log.jsonl "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to listen on: 127.0.0.1 (this machine only, the "
        "default), a Tailscale address (only the tailnet), or 0.0.0.0 "
        "(every address)",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
        help="Folder for each log's read cache (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Serve the viewer until Ctrl-C.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.
    """
    args = parse_args(argv)
    root = args.results.resolve()
    if not root.is_dir():
        raise SystemExit(f"No results folder at {root}")
    server = ViewerServer((args.host, args.port), root, args.cache)
    print(f"Run viewer over {root}. Open:", flush=True)
    for line in links(args.host, server.server_port):
        print(f"  {line}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()

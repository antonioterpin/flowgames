#!/usr/bin/env python3
"""Collect local W&B measurements during a launch or replay archived logs."""

import argparse
import json
import os
import re
import signal
import subprocess
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from types import FrameType
from typing import Any, TextIO

PYTHON_LOG = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) .*?\] (.*)")
PYTHON_EVENTS = {
    "wandb.init called with sweep_config:": "init_started",
    "run started, returning control to user process": "init_finished",
    "finishing run ": "finish_started",
}
CORE_EVENTS = {
    "stream: started": "stream_opened",
    "stream: closed": "stream_closed",
    "stream: all finished": "stream_closed",
}


def now() -> str:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def log_event(name: str, line: str) -> dict[str, Any] | None:
    """Extract one event while keeping credentials and request bodies out."""
    if name == "debug.log":
        match = PYTHON_LOG.match(line)
        if match:
            stamp, message = match.groups()
            for prefix, event in PYTHON_EVENTS.items():
                if message.startswith(prefix):
                    # These timestamps use the experiment host's local time.
                    stamp = datetime.fromisoformat(stamp.replace(",", "."))
                    return {
                        "timestamp": stamp.astimezone(timezone.utc).isoformat(),
                        "event": event,
                    }
        return None

    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict) or "time" not in record:
        return None
    message = record.get("msg")
    event = CORE_EVENTS.get(message) if isinstance(message, str) else None
    details = {}
    if message == "filestream: request sent":
        status = str(record.get("status", "")).split()
        if status and status[0].isdigit() and 200 <= int(status[0]) < 300:
            event = "filestream_success"
            details["status"] = int(status[0])
    elif record.get("status") == 429:
        event = "http_429"
        details = {
            "status": 429,
            "filestream": record.get("url", "")
            .split("?")[0]
            .endswith("/file_stream"),
            "retry_logged": message == "api: retrying HTTP error",
        }
    if event:
        timestamp = datetime.fromisoformat(
            record["time"].replace("Z", "+00:00")
        ).astimezone(timezone.utc)
        return {"timestamp": timestamp.isoformat(), "event": event, **details}
    return None


class Collector:
    """Read each per-run log incrementally and derive lifecycle measurements."""

    def __init__(self, output: TextIO) -> None:
        """Write measurements to the supplied JSONL stream."""
        self.output = output
        self.offsets: dict[Path, int] = {}
        self.active: set[str] = set()
        self.closed: set[str] = set()
        self.starts: dict[tuple[str, str], datetime] = {}

    def write(self, record: dict[str, Any]) -> None:
        """Append one measurement."""
        self.output.write(json.dumps(record) + "\n")

    def scan(self, runs: Iterable[Path]) -> None:
        """Read new complete lines and emit their measurements."""
        events = []
        for run in runs:
            run_id = run.name.rsplit("-", 1)[-1]
            for name in ("debug.log", "debug-internal.log"):
                path = run / "logs" / name
                offset = self.offsets.get(path, 0)
                try:
                    if path.stat().st_size <= offset:
                        continue
                    with path.open("rb") as source:
                        source.seek(offset)
                        while line := source.readline():
                            if not line.endswith(b"\n"):
                                break
                            offset = source.tell()
                            event = log_event(
                                name, line.decode("utf-8", errors="replace")
                            )
                            if event:
                                events.append({"run_id": run_id, **event})
                except FileNotFoundError:
                    continue
                self.offsets[path] = offset
        for record in sorted(
            events, key=lambda event: datetime.fromisoformat(event["timestamp"])
        ):
            self._record_event(record)
        self.output.flush()

    def _record_event(self, record: dict[str, Any]) -> None:
        run_id = record["run_id"]
        event = record["event"]
        if event == "stream_closed":
            if run_id in self.closed:
                return
            self.closed.add(run_id)
        timestamp = datetime.fromisoformat(record["timestamp"])
        if event in ("init_started", "finish_started"):
            self.starts.setdefault((run_id, event), timestamp)
        if event in ("init_finished", "stream_closed"):
            start_event = (
                "init_started" if event == "init_finished" else "finish_started"
            )
            start = self.starts.pop((run_id, start_event), None)
            if start is not None and start <= timestamp:
                record["duration_seconds"] = (timestamp - start).total_seconds()
        if event == "stream_opened":
            self.active.add(run_id)
            record["active_streams"] = len(self.active)
        elif event == "stream_closed":
            self.active.discard(run_id)
            record["active_streams"] = len(self.active)
        self.write(record)


def processes() -> dict[int, tuple[str, int, int, int]]:
    """Read process identity, ancestry and resident pages from /proc."""
    result = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            head, tail = path.read_text(errors="replace").rsplit(")", 1)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        pid, name = head.split(" (", 1)
        fields = tail.split()
        if fields[0] != "Z":
            result[int(pid)] = (
                name,
                int(fields[1]),
                int(fields[19]),
                int(fields[21]),
            )
    return result


def sample_memory(
    collector: Collector, launcher: int, known_cores: dict[int, int]
) -> dict[int, int]:
    """Sample RSS for the launcher and its logging processes."""
    snapshot = processes()
    cores = {}
    hosts = {launcher}
    for pid, (name, parent, start, _) in snapshot.items():
        if name != "wandb-core":
            continue
        ancestor = parent
        while ancestor in snapshot and ancestor != launcher:
            ancestor = snapshot[ancestor][1]
        if ancestor == launcher or known_cores.get(pid) == start:
            cores[pid] = start
            if parent in snapshot and parent != 1 and ancestor == launcher:
                hosts.add(parent)

    timestamp = now()
    page_size = os.sysconf("SC_PAGE_SIZE")
    for role, pids in (("logging_host", hosts), ("wandb_core", cores.keys())):
        for pid in sorted(pids & snapshot.keys()):
            name, _, start, rss_pages = snapshot[pid]
            collector.write(
                {
                    "timestamp": timestamp,
                    "event": "process_memory",
                    "role": role,
                    "pid": pid,
                    "name": name,
                    "start_ticks": start,
                    "rss_bytes": rss_pages * page_size,
                }
            )
    return cores


def run_live(collector: Collector, directory: Path, command: list[str]) -> int:
    """Wait for the launcher and its cores, then drain the local logs."""
    directory.mkdir()
    child = subprocess.Popen(
        command,
        env={**os.environ, "WANDB_DIR": str(directory)},
        start_new_session=True,
    )

    def forward_signal(signum: int, _frame: FrameType | None) -> None:
        if child.poll() is None:
            child.send_signal(signum)

    signal.signal(signal.SIGINT, forward_signal)
    signal.signal(signal.SIGTERM, forward_signal)
    cores = {}
    next_sample = 0
    while True:
        collector.scan((directory / "wandb").glob("*run-*"))
        returncode = child.poll()
        if time.monotonic() >= next_sample:
            cores = sample_memory(collector, child.pid, cores)
            collector.output.flush()
            next_sample = time.monotonic() + 5
        if returncode is not None and not cores:
            collector.scan((directory / "wandb").glob("*run-*"))
            collector.write(
                {
                    "timestamp": now(),
                    "event": "monitor_finished",
                    "launcher_returncode": returncode,
                    "unclosed_streams": sorted(collector.active),
                }
            )
            return returncode if returncode >= 0 else 128 - returncode
        time.sleep(1)


def main() -> int:
    """Run the selected collection mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser(
        "run", help="Launch the experiment and collect through finalization"
    )
    live.add_argument("output", type=Path, help="New JSONL output file")
    live.add_argument(
        "command", nargs=argparse.REMAINDER, help="Experiment command after --"
    )
    replay = modes.add_parser("replay", help="Read existing per-run logs")
    replay.add_argument(
        "wandb_dir", type=Path, help="Directory containing W&B run directories"
    )
    replay.add_argument("output", type=Path, help="New JSONL output file")
    replay.add_argument(
        "--training-run",
        help="Exact training_run value in the Python config log",
    )
    args = parser.parse_args()
    if args.mode == "run":
        command = (
            args.command[1:] if args.command[:1] == ["--"] else args.command
        )
        if not command:
            parser.error("run requires an experiment command")
        directory = args.output.resolve().with_suffix(".wandb-local")
        if directory.exists():
            parser.error(f"run directory already exists: {directory}")
        with args.output.open("x", encoding="utf-8") as output:
            return run_live(Collector(output), directory, command)

    runs = sorted(args.wandb_dir.glob("*run-*"))
    if args.training_run:
        keys = (
            f"'training_run': {args.training_run!r}",
            f'"training_run": {json.dumps(args.training_run)}',
        )
        matching = []
        for run in runs:
            log = run / "logs" / "debug.log"
            if log.is_file():
                content = log.read_text(encoding="utf-8", errors="replace")
                if any(key in content for key in keys):
                    matching.append(run)
        runs = matching
    if not runs:
        parser.error("no matching W&B run directories")
    with args.output.open("x", encoding="utf-8") as output:
        Collector(output).scan(runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Read Goggles events and publish campaign metadata through Goggles."""

import json
from pathlib import Path
from typing import Any

import goggles as gg


def read_events(root: Path) -> list[dict[str, Any]]:
    """Read the local Goggles event stream in delivery order."""
    path = root / "log.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_artifact(root: Path, name: str) -> dict[str, Any]:
    """Read the most recent named JSON artifact referenced by Goggles."""
    for event in reversed(read_events(root)):
        if event["kind"] == "artifact" and event.get("extra.name") == name:
            return json.loads((root / event["payload"]).read_text())
    raise FileNotFoundError(f"No Goggles artifact {name!r} in {root}")


def log_artifact(root: Path, name: str, data: dict[str, Any]) -> None:
    """Publish stage metadata and drain Goggles before returning.

    Call between episodes or training sessions, after their loggers finish.
    """
    scope = f"flowgames.experiments.quieting.metadata.{name}"
    try:
        gg.attach(gg.LocalStorageHandler(root), scopes=[scope])
        gg.get_logger(__name__, scope=scope, with_metrics=True).artifact(
            data, step=0, name=name, format="json", async_mode=False
        )
    finally:
        gg.finish()

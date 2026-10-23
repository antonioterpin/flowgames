"""Read campaign events and artifacts from Goggles local storage."""

import json
from pathlib import Path
from typing import Any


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

"""Read local records and write atomic experiment metadata."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import goggles as gg

from flowgames.logging import attach_console


def read_events(root: Path) -> list[dict[str, Any]]:
    """Read recorded events in delivery order."""
    path = root / "log.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_artifact(root: Path, name: str) -> dict[str, Any]:
    """Read the most recent named JSON artifact referenced by the event log."""
    for event in reversed(read_events(root)):
        if event["kind"] == "artifact" and event.get("extra.name") == name:
            return json.loads((root / event["payload"]).read_text())
    raise FileNotFoundError(f"No recorded artifact {name!r} in {root}")


def file_digest(path: Path) -> str:
    """Hash a file without loading large image caches into memory.

    Args:
        path: File to hash.

    Returns:
        SHA256 digest of its bytes.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value: Any) -> str:
    """Hash a JSON-serializable configuration or result identity.

    Args:
        value: Object to encode canonically.

    Returns:
        SHA256 digest of the sorted JSON representation.
    """
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Replace a complete JSON document atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


@contextmanager
def local_logging(root: Path, scope: str) -> Iterator[gg.GogglesLogger]:
    """Save scoped recording outputs and flush them before returning."""
    handler_name = f"channel_tracking:{root.resolve()}"
    try:
        attach_console()
        gg.attach(
            gg.LocalStorageHandler(root, name=handler_name),
            scopes=[scope],
        )
        try:
            yield gg.get_logger(__name__, scope=scope, with_metrics=True)
        finally:
            gg.detach(handler_name, scope)
    finally:
        gg.finish()

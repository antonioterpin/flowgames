"""Write collection payloads and their acquisition metadata synchronously."""

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Literal

import goggles as gg


class RecordingWriter(AbstractContextManager):
    """Record images, arrays, and JSON with paths indexed in log.jsonl."""

    def __init__(self, path: Path):
        self.path = path
        self.handler = gg.LocalStorageHandler(path=path)

    def __enter__(self):
        self.handler.open()
        return self

    def __exit__(self, *_exc):
        self.handler.close()

    def write(
        self,
        kind: Literal["image", "vector_field", "artifact"],
        name: str,
        payload,
        **metadata,
    ) -> Path:
        """Persist one payload and reject an unsuccessful write."""
        directory, extension = {
            "image": ("images", "png"),
            "vector_field": ("vector_fields", "npy"),
            "artifact": ("artifacts", "json"),
        }[kind]
        path = self.path / directory / f"{name}.{extension}"
        if path.exists():
            raise FileExistsError(path)
        self.handler.handle(
            gg.Event(
                kind=kind,
                scope=f"flowgames.collection.{self.path.name}",
                payload=payload,
                filepath=__file__,
                lineno=0,
                extra=dict(name=name, format=extension, **metadata),
            )
        )
        if not path.is_file():
            raise OSError(f"Recording payload was not written: {path}")
        return path

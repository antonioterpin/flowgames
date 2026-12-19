"""Read and write ART of PIV pair manifests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

FIELDS = ["frame1", "frame2", "label", "split"]


def read_manifest(manifest: Path) -> list[dict]:
    """Resolve frame paths and validate recording splits and labels."""
    manifest = manifest.resolve()
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Expected manifest columns {FIELDS}.")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty manifest.")
    used: set[Path] = set()
    recordings: dict[Path, tuple[str, int]] = {}
    labels: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    resolved = []
    for row in rows:
        split, label = row["split"], int(row["label"])
        if split not in ("train", "val", "test") or label not in (0, 1):
            raise ValueError(
                "Expected explicit train/val/test splits and labels A=0,B=1."
            )
        paths = [
            (manifest.parent / row[key]).resolve()
            for key in ("frame1", "frame2")
        ]
        if paths[0].parent != paths[1].parent:
            raise ValueError("A pair crosses recording directories.")
        for path in paths:
            if path in used:
                raise ValueError("A frame is reused across pairs or splits.")
            used.add(path)
        # All exported recordings keep their frames together in one directory.
        identity = paths[0].parent
        if identity in recordings and recordings[identity] != (split, label):
            raise ValueError("A recording crosses splits or labels.")
        recordings[identity] = (split, label)
        labels[split].add(label)
        resolved.append(
            dict(
                frame1=str(paths[0]),
                frame2=str(paths[1]),
                label=label,
                split=split,
            )
        )
    if labels["train"] != {0, 1} or labels["val"] != {0, 1}:
        raise ValueError(
            "Training and validation must each contain both labels."
        )
    return resolved


def write_manifest(output: Path) -> Path:
    """Write relative pairs from completed recording exports."""
    paths = [
        *output.glob("recordings/*/recording.json"),
        *output.glob("recordings/*/artifacts/recording.json"),
    ]
    records = [json.loads(path.read_text()) for path in sorted(paths)]
    temporary = output / "pairs.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for record in records:
            for index in record["pair_indices"]:
                frames = record.get("frame_directory", "frames")
                prefix = f"recordings/{record['record_id']}/{frames}"
                writer.writerow(
                    dict(
                        frame1=f"{prefix}/frame{index:06d}.png",
                        frame2=f"{prefix}/frame{index + 1:06d}.png",
                        label=record["label"],
                        split=record["split"],
                    )
                )
    path = output / "pairs.csv"
    temporary.replace(path)
    return path


def write_prepared_manifest(output: Path, rows: list[dict]) -> None:
    """Write resolved pairs for dataset preparation."""
    with (output / "pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

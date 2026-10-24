"""Exercise dataset export with local Goggles-shaped recordings."""

import csv
import io
import json
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.image_collection.setup_v1.run_one import export_recording

MOTOR_CONFIG = {
    "motor_ids": [8, 20, 2, 6],
    "max_actuation_speed": [350.0, 400.0, 150.0, 200.0],
}
RPM_FIELDS = (
    "cylinder2_command_rpm",
    "cylinder6_command_rpm",
    "propeller8_command_rpm",
    "propeller20_command_rpm",
)


@pytest.fixture
def recording(tmp_path):
    """Provide commands, three pairs, and an incomplete trailing pair."""
    root = tmp_path / "runs/collection_test"
    root.mkdir(parents=True)
    trajectory = tmp_path / "executed.npz"
    np.savez(trajectory, prop_8=[0.2, 0.4], cyl_2=[0.5, -0.5])
    events = []
    scope = "flowgames.episode0.myactuator"
    for step, stamp, values in (
        (10, 1.0, [0.2, -0.4, 0.5, -0.25]),
        (20, 2.0, [-0.4, 0.2, -0.5, 0.25]),
    ):
        command = dict(zip(MOTOR_CONFIG["motor_ids"], values))
        events.append(
            {"scope": scope, "payload": f"Set actuation to {command}."}
        )
        for index, value in enumerate(values):
            events.append(
                {
                    "kind": "metric",
                    "scope": scope,
                    "step": step,
                    "extra.custom_step": {"time": stamp},
                    "payload": {f"myactuator/command_speed_{index}": value},
                }
            )
    for pair, stamp in enumerate((0.5, 1.1, 2.1, 3.1)):
        for camera in (1, 2):
            if pair == 3 and camera == 2:
                continue
            name = f"pair{pair}_image{camera}.png"
            ok, encoded = cv2.imencode(
                ".png", np.full((3, 4), pair * 20 + camera, dtype=np.uint8)
            )
            assert ok, "Fixture PNG encoding failed"
            (root / name).write_bytes(encoded.tobytes())
            events.append(
                {
                    "kind": "image",
                    "scope": "flowgames.episode0.vision",
                    "step": pair * 2 + camera,
                    "extra.name": f"vision/image{camera}",
                    "payload": name,
                    "extra.custom_step": {"time": stamp + (camera - 1) * 0.001},
                }
            )
    (root / "log.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    return root, trajectory, events


def read_rows(archive):
    """Decode exported command annotations."""
    return list(
        csv.DictReader(io.StringIO(archive.read("controls.csv").decode()))
    )


def test_zip_pairs_commands_and_executed_trajectory(recording, monkeypatch):
    """Export complete pairs and logged changing four-motor commands only."""
    root, trajectory, _ = recording
    monkeypatch.setenv("WANDB_DIR", "/nonexistent/unrelated-wandb")
    dataset = export_recording(root, trajectory, MOTOR_CONFIG)
    assert dataset == root / "dataset.zip", "Wrong destination"
    with zipfile.ZipFile(dataset) as archive:
        assert archive.testzip() is None, "ZIP integrity check failed"
        rows = read_rows(archive)
        assert len(rows) == 3, "Expected exactly one row per complete pair"
        assert [key for key in rows[0] if key.endswith("_command_rpm")] == list(
            RPM_FIELDS
        ), "Default layout must retain its historical command columns"
        manifest = json.loads(archive.read("manifest.json"))
        run = manifest["runs"][0]
        assert run["pairs"] == 3, "Wrong manifest pair count"
        assert run["images"] == 6, "Wrong manifest image count"
        assert (
            archive.read(run["trajectory_path"]) == trajectory.read_bytes()
        ), "Executed trajectory bytes changed"
        for pair, row in enumerate(rows):
            for camera in (1, 2):
                destination = row[f"image{camera}_path"]
                assert destination.startswith(root.name + "/"), "Wrong grouping"
                assert (
                    archive.read(destination)
                    == (root / f"pair{pair}_image{camera}.png").read_bytes()
                ), "Image pairing or bytes changed"
        assert (
            rows[0]["status"] == "no_preceding_logged_command"
        ), "Missing annotation was not flagged"
        assert all(
            rows[0][field] == "" for field in RPM_FIELDS
        ), "Commands must not be reconstructed from the trajectory"
        for row, expected in zip(
            rows[1:], ([75, -50, 70, -160], [-75, 50, -140, 80])
        ):
            assert row["status"] == "matched_logging_time", "Wrong status"
            assert [
                float(row[field]) for field in RPM_FIELDS
            ] == expected, (
                "Wrong motor ordering, logged command, or RPM normalization"
            )
        assert rows[1]["image_pair_timestamp_s"] == "1.1", "Lost image time"
        assert (
            rows[1]["image2_logging_timestamp_s"] == "1.101"
        ), "Lost image2 time"
        assert rows[1]["command_timestamp_s"] == "1.0", "Lost command time"
        assert (
            "not_acquisition_or_application" in rows[1]["timestamp_basis"]
        ), "Logging timestamps must not claim exposure synchronization"


@pytest.mark.parametrize(
    "mode", ["missing", "no_application_evidence", "failed"]
)
def test_missing_or_unverified_commands(recording, mode):
    """Keep image rows and truthful status when command evidence is missing."""
    root, trajectory, events = recording
    if mode == "missing":
        events = [event for event in events if event.get("kind") == "image"]
        expected = "no_preceding_logged_command"
    else:
        events = [
            event
            for event in events
            if not isinstance(event["payload"], str)
            or not event["payload"].startswith("Set actuation to")
        ]
        expected = "application_unverified"
        if mode == "failed":
            expected = "failed_command_application"
            events.insert(
                0,
                {
                    "scope": "flowgames.episode0.myactuator",
                    "payload": (
                        "Too many attempts to set actuation... Skipping."
                    ),
                },
            )
    (root / "log.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    with zipfile.ZipFile(
        export_recording(root, trajectory, MOTOR_CONFIG)
    ) as archive:
        rows = read_rows(archive)
        assert len(rows) == 3, "Missing annotations must not discard pairs"
        assert rows[1]["status"] == expected, "Wrong missing-evidence status"
        if mode != "no_application_evidence":
            assert all(
                rows[1][field] == "" for field in RPM_FIELDS
            ), "Unavailable commands must remain blank"


@pytest.mark.parametrize("failure", ["image", "trajectory", "publish"])
def test_export_failure_preserves_sources(recording, monkeypatch, failure):
    """A failed write never alters source logs, PNGs, or the replay NPZ."""
    root, trajectory, _ = recording
    before = {path: path.read_bytes() for path in root.iterdir()}
    original_npz = trajectory.read_bytes()
    original_write = zipfile.ZipFile.write

    def fail_write(self, filename, *args, **kwargs):
        if Path(filename).suffix == (".png" if failure == "image" else ".npz"):
            raise OSError("injected export failure")
        return original_write(self, filename, *args, **kwargs)

    if failure == "publish":

        def fail_publish(*args):
            raise OSError("injected export failure")

        monkeypatch.setattr(os, "link", fail_publish)
    else:
        monkeypatch.setattr(zipfile.ZipFile, "write", fail_write)
    with pytest.raises(OSError, match="injected export failure"):
        export_recording(root, trajectory, MOTOR_CONFIG)
    assert {
        path: path.read_bytes() for path in root.iterdir()
    } == before, (
        "Export failure changed source recordings or left a partial ZIP"
    )
    assert trajectory.read_bytes() == original_npz, "Source trajectory changed"


def test_existing_dataset_is_never_overwritten(recording):
    """An existing dataset survives a repeated export attempt byte for byte."""
    root, trajectory, _ = recording
    dataset = export_recording(root, trajectory, MOTOR_CONFIG)
    original = dataset.read_bytes()
    with pytest.raises(FileExistsError):
        export_recording(root, trajectory, MOTOR_CONFIG)
    assert dataset.read_bytes() == original, "Existing dataset was overwritten"


@pytest.mark.parametrize("application_evidence", [True, False])
def test_remapped_motor_annotations(recording, application_evidence):
    """Use executed IDs and scales, including the recorded vector fallback."""
    root, trajectory, events = recording
    # Deliberately non-sorted IDs ensure scales follow configuration order.
    ids = [43, 41, 42, 40]
    config = {**MOTOR_CONFIG, "motor_ids": ids}
    for event in events:
        payload = event["payload"]
        if isinstance(payload, str) and payload.startswith("Set actuation to"):
            if application_evidence:
                for old, new in zip(MOTOR_CONFIG["motor_ids"], ids):
                    payload = payload.replace(f"{old}:", f"{new}:")
                event["payload"] = payload
            else:
                event["payload"] = "No application evidence"
    (root / "log.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    with zipfile.ZipFile(export_recording(root, trajectory, config)) as archive:
        rows = read_rows(archive)
        fields = [f"motor{mid}_command_rpm" for mid in sorted(ids)]
        assert [
            key for key in rows[0] if key.endswith("_command_rpm")
        ] == fields, (
            "Columns must identify actual motors in stable numeric order"
        )
        assert all(
            rows[0][field] == "" for field in fields
        ), "A pair before any command must retain empty RPM annotations"
        for row, expected in zip(
            rows[1:], ([-50, -160, 75, 70], [50, 80, -75, -140])
        ):
            assert [
                float(row[field]) for field in fields
            ] == expected, (
                "Remapped commands must use each motor's recorded RPM scale"
            )
            assert row["status"] == (
                "matched_logging_time"
                if application_evidence
                else "application_unverified"
            ), "Remapping must preserve command application evidence"
        manifest = json.loads(archive.read("manifest.json"))
        assert (
            manifest["runs"][0]["motor_ids"] == ids
        ), "Manifest must retain the executed motor mapping"

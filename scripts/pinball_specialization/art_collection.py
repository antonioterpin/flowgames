"""Collect and export the approved PR-70 pinball recordings.

The existing capture process owns the camera temporarily. The persistent CAN
owner is never stopped: propellers remain 8=-200 and 20=+200 RPM.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from common import OUT, ROOT, SITE, image_mask, preprocess, short_pair_indices

SESSION = OUT / "art_training/session_20261025T2358Z"
PREFIX = "art_20261025T2358Z"
PYTHON = ROOT / ".venv/bin/python"
REGIMES = {
    "dis": [("opposingback", [-150, -150, 150]), ("counter", [150, -150, 0])],
    "roi": [("positive", [150, 150, 150]), ("jetforward", [150, -150, 150]),
            ("reverse_frontpositive", [-150, 150, 150])],
}


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def plan() -> list[dict]:
    records = []
    for split, case, repeats in [("train", "dis", 3), ("train", "roi", 3),
                                  ("val", "dis", 1), ("val", "roi", 1)]:
        for repeat in range(1, repeats + 1):
            order = list(range(len(REGIMES[case])))
            if repeat % 2 == 0:
                order.reverse()
            for label in order:
                regime, rpms = REGIMES[case][label]
                trial = f"{PREFIX}_{case}_{split}{repeat:02d}"
                records.append(dict(case=case, split=split, repeat=repeat,
                                    label=label, regime=regime, cylinders_rpm=rpms,
                                    trial=trial, record_id=f"{case}_{split}{repeat:02d}_{regime}",
                                    archive=str(OUT / "captures" / f"{trial}_{regime}.npz"),
                                    settle_seconds=30, frame_count=3600,
                                    requested_duration_seconds=60))
    return records


def validate_record(record: dict) -> dict:
    with np.load(record["archive"], allow_pickle=False) as data:
        frames = data["frames"]
        blocks = data["block_ids"]
        stamps = data["timestamps_ns"]
        command = record["cylinders_rpm"] + [-200, 200]
        if frames.dtype != np.uint8 or frames.shape != (3600, 896, 1028):
            raise ValueError(f"Unexpected raw frames: {frames.shape}, {frames.dtype}")
        if not np.all(np.diff(blocks) == 1):
            raise ValueError("Nonconsecutive camera blocks: recording needs review")
        if not np.all(np.diff(stamps) > 0):
            raise ValueError("Nonmonotonic camera timestamps")
        duration = float((stamps[-1] - stamps[0]) / 1e9)
        if not 59 <= duration <= 61:
            raise ValueError(f"Unexpected duration: {duration}")
        np.testing.assert_array_equal(data["motor_ids"], [3, 4, 5, 8, 20])
        np.testing.assert_array_equal(data["command_rpm"], command)
        if not np.all(data["frame_command_rpm"] == np.array(command)):
            raise ValueError("Command changed inside a labeled recording")
        feedback = json.loads(str(data["feedback_samples_json"]))
        if not feedback:
            raise ValueError("Missing motor feedback")
        for state in feedback:
            for motor, target in zip((3, 4, 5, 8, 20), command, strict=True):
                if state["command_rpm"][str(motor)] != target:
                    raise ValueError("Feedback command differs from planned recording")
                if abs(state["measured_rpm"][str(motor)] - target) > 30:
                    raise ValueError("Motor tracking exceeded the established tolerance")
        phases = []
        for start in (0, 900, 1800, 2700, 3592):
            _, phase = short_pair_indices(dict(frames=frames[start:start + 8],
                                              block_ids=blocks[start:start + 8]))
            phases.append(dict(start=start, **phase))
        parities = {p["short_start_block_parity"] for p in phases}
        if len(parities) != 1:
            raise ValueError(f"Illumination phase changed: {phases}")
        parity = parities.pop()
        indices = np.flatnonzero(blocks[:-1] % 2 == parity)
        a, b = [preprocess(frame) for frame in frames[indices[0]:indices[0] + 2]]
        support = float(image_mask(a, b).mean())
        return dict(pair_indices=indices.tolist(), phase_checks=phases,
                    duration_seconds=duration, pair_count=len(indices),
                    first_host_unix=float(data["frame_host_unix"][0]),
                    last_host_unix=float(data["frame_host_unix"][-1]),
                    median_frame_interval_ms=float(np.median(np.diff(stamps)) / 1e6),
                    particle_supported_fraction=support,
                    raw_percentiles=np.percentile(frames[0], [0, 50, 99, 99.9, 100]).tolist(),
                    first_block=int(blocks[0]), last_block=int(blocks[-1]),
                    feedback_samples=feedback)


def export_record(record: dict, audit: dict) -> dict:
    folder = SESSION / record["case"] / "recordings" / record["record_id"]
    raw_dir, frame_dir = folder / "sensor_raw", folder / "frames"
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((SESSION / "camera_config.json").read_text())
    homography = np.asarray(config["homography"])
    with np.load(record["archive"], allow_pickle=False) as data:
        frames = data["frames"]
        blocks, stamps, host_times = (data[k] for k in ("block_ids", "timestamps_ns", "frame_host_unix"))

        def write_frame(index: int) -> dict:
            raw = frames[index]
            corrected = cv2.warpPerspective(raw, homography, (1028, 896))
            filename = f"frame{index:06d}.png"
            raw_path, corrected_path = raw_dir / filename, frame_dir / filename
            for path, image in ((raw_path, raw), (corrected_path, corrected)):
                if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Could not write {path}")
            return dict(index=index, block_id=int(blocks[index]),
                        camera_timestamp_ns=int(stamps[index]), host_unix=float(host_times[index]),
                        raw_pixels_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                        corrected_pixels_sha256=hashlib.sha256(corrected.tobytes()).hexdigest())

        with ThreadPoolExecutor(max_workers=12) as writers:
            frame_metadata = list(writers.map(write_frame, range(len(frames))))
    metadata = dict(**record, **audit, frames=frame_metadata,
                    camera_correction="OpenCV warpPerspective, frozen homography; uint8, native 1028x896",
                    raw_policy="Untouched sensor PNGs retained; pairs.csv references camera-corrected PNGs, as approved. No crop/cap/blur/resize in these PNGs.")
    atomic_json(folder / "recording.json", metadata)
    print("EXPORTED", record["record_id"], audit["pair_count"], flush=True)
    return metadata


def write_manifests(records: list[dict]) -> None:
    for case in REGIMES:
        path = SESSION / case / "pairs.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["frame1", "frame2", "label", "split"])
            writer.writeheader()
            for record in records:
                if record["case"] != case:
                    continue
                metadata = json.loads((path.parent / "recordings" / record["record_id"] / "recording.json").read_text())
                prefix = f"recordings/{record['record_id']}/frames"
                for index in metadata["pair_indices"]:
                    writer.writerow(dict(frame1=f"{prefix}/frame{index:06d}.png",
                                         frame2=f"{prefix}/frame{index + 1:06d}.png",
                                         label=record["label"], split=record["split"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    records = plan()
    atomic_json(SESSION / "collection_plan.json", dict(records=records,
                protocol_pr="https://github.com/fbanelli/flowgym/pull/70",
                protocol_commit="5550b78fc3cf9434b67bd54d7f530cf3bf7a7ab9",
                ordering="DIS training, ROI training, DIS validation, ROI validation",
                training="After all collection, two augmented agents in parallel on separate GPUs",
                propellers_rpm={8: -200, 20: 200}, illumination_interval_us=2500,
                camera_frames_per_second=60, approximately_pairs_per_second=30,
                export_approval="Preserve sensor and camera-corrected PNGs; pairs.csv uses corrected frames"))
    if not args.collect:
        print(json.dumps(records, indent=2))
        return
    child = None
    completed = []
    pending_exports = []
    environment = dict(os.environ, FLOWGAMES_SIM="false", CUDA_VISIBLE_DEVICES="3",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONUNBUFFERED="1")

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    status = dict(state="collecting", started_utc=datetime.now(timezone.utc).isoformat(), total=20)
    try:
        with ThreadPoolExecutor(max_workers=1) as exporter:
            for index, record in enumerate(records):
                status.update(completed=len(completed), current=record, updated_unix=time.time())
                atomic_json(SITE / "art-training.json", status)
                if not Path(record["archive"]).exists():
                    log_path = SESSION / "logs" / (record["record_id"] + ".log")
                    with log_path.open("w") as log:
                        command = [str(PYTHON), "scripts/pinball_specialization/capture.py",
                                   "--settle", "30", "--frames", "3600", "--uncompressed",
                                   "--trial", record["trial"], "--regimes", record["regime"]]
                        print("CAPTURE", index + 1, "/ 20", record["record_id"], flush=True)
                        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
                        while child.poll() is None:
                            time.sleep(1)
                            for future in pending_exports:
                                if future.done():
                                    future.result()
                            status["updated_unix"] = time.time()
                            atomic_json(SITE / "art-training.json", status)
                        if child.returncode:
                            raise RuntimeError(f"Capture failed: {log_path}")
                        child = None
                audit = validate_record(record)
                atomic_json(SESSION / "logs" / (record["record_id"] + "_audit.json"), audit)
                print("VALIDATED", record["record_id"], audit["pair_count"], "pairs; particle support", audit["particle_supported_fraction"], flush=True)
                pending_exports.append(exporter.submit(export_record, record, audit))
                completed.append(record["record_id"])
            status.update(state="exporting", completed=20, current=None, updated_unix=time.time())
            atomic_json(SITE / "art-training.json", status)
            for future in pending_exports:
                future.result()
        write_manifests(records)
        status.update(state="collected", completed=20, updated_unix=time.time(), session=str(SESSION))
        atomic_json(SITE / "art-training.json", status)
        print("COLLECTION COMPLETE", SESSION, flush=True)
    except BaseException as error:
        status.update(state="error", error=str(error), completed=len(completed), updated_unix=time.time())
        atomic_json(SITE / "art-training.json", status)
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        atomic_json(OUT / "cylinder_request.json", dict(cylinders_rpm=[0, 0, 0], trial="idle", deadline_unix=time.time() + 1))
        with (SESSION / "logs" / "restored_preview.log").open("a") as preview_log:
            preview = subprocess.Popen([str(PYTHON), "scripts/pinball_specialization/live_preview.py"],
                                       cwd=ROOT, env=environment, stdout=preview_log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        print("LIVE PREVIEW PID", preview.pid, flush=True)


if __name__ == "__main__":
    main()

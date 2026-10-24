"""Collect real quieting pairs through Goggles and read their saved labels."""

import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import goggles as gg
import numpy as np
import psutil
import pytest
from PIL import Image

from experiments.quieting.collect import collect
from experiments.quieting.config import Study, load_study

CONFIG = Path("src/experiments/quieting/configs/nominal.yaml")


@pytest.fixture
def study() -> Study:
    """Use a tiny physical problem with real DIS and particle rendering."""
    nominal = load_study(CONFIG)
    return replace(
        nominal,
        task=replace(
            nominal.task,
            grid=32,
            fine_mode=4,
            dt=0.01,
            cadence=0.02,
            horizon=0.04,
            initial_broad=0.1,
        ),
        camera=replace(nominal.camera, size=32, diameter=1.5),
        estimators=tuple(
            {
                "name": name,
                "estimator": "dis_jax",
                "config": {
                    "patch_size": 5,
                    "patch_stride": 4,
                    "grad_desc_iters": 1,
                    "levels": 1,
                    "start_level": 0,
                    "output_full_res": True,
                    "var_refine_iters": 0,
                    "use_temporal_propagation": False,
                },
            }
            for name in ("specialist0", "specialist1", "reference")
        ),
        splits={"train": (10,), "validation": (20,), "test": (30,)},
        teachers=("ideal_pair", "reference"),
    )


def test_collection_round_trip(study: Study, tmp_path: Path) -> None:
    """Each pair retains its frames, material displacement and next command."""
    output = tmp_path / "data"
    raw = {
        **asdict(study),
        "output": str(output),
        "collect_splits": ["train", "validation"],
    }
    gg.save_configuration(gg.PrettyConfig(raw), str(tmp_path / "mini.yaml"))
    execution = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.quieting.run",
            "--config-dir",
            str(tmp_path),
            "--config-name",
            "mini",
        ],
        env={
            **os.environ,
            "GOGGLES_SOCKET": str(tmp_path / "gg.sock"),
            "GOGGLES_DEDICATED_HOST": "1",
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    pids = re.findall(
        r"Started process '(quieting_\w+)'.*pid=(\d+)",
        execution.stdout + execution.stderr,
    )
    assert {name for name, _ in pids} == {
        "quieting_channel",
        "quieting_camera",
        "quieting_actor",
    }, "The environment must launch the physical, camera and actor processes"
    assert all(
        not psutil.pid_exists(int(pid)) for _, pid in pids
    ), "Environment shutdown must reap every component and actor"
    events = [
        json.loads(row)
        for row in (output / "log.jsonl").read_text().splitlines()
    ]
    complete = [
        e
        for e in events
        if e["kind"] == "artifact" and e["extra.name"].endswith("/complete")
    ]
    assert (
        len(complete) == 4
    ), "Every selected seed/teacher episode must complete"
    assert not any(
        e.get("extra.split") == "test" for e in events
    ), "Hold out test seeds"
    for split, seed in (("train", 10), ("validation", 20)):
        for method in study.teachers:
            prefix = f"{split}/{seed}-{method}"
            frames = [
                np.asarray(
                    Image.open(output / "images" / prefix / f"frame_{i}.png")
                )
                for i in range(3)
            ]
            assert all(
                f.shape == (32, 32) and f.dtype == np.uint8 for f in frames
            ), "Store raw grayscale pixels"
            pairs = [
                e
                for e in events
                if e["kind"] == "metric"
                and e.get("extra.method") == method
                and e.get("extra.seed") == seed
            ]
            assert (
                len(pairs) == study.task.intervals
            ), "Emit one diagnostic row per completed pair"
            for step, pair in enumerate(pairs):
                truth = np.load(
                    output / "vector_fields" / prefix / f"truth_{step + 1}.npy"
                )
                assert truth.shape == (
                    32,
                    32,
                    2,
                ), "Labels are dense x/y pixel displacements"
                assert np.isfinite(
                    truth
                ).all(), "Material displacements must be finite"
                assert pair["time"] == pytest.approx(
                    step * study.task.cadence
                ), "Step is command time"
                assert pair["payload"]["choice"] == (
                    -1 if method == "ideal_pair" else 2
                ), "Use the declared feedback teacher"
                assert np.all(
                    np.abs(pair["payload"]["commands"])
                    <= study.controller.bounds
                ), "Respect actuator bounds"
            np.testing.assert_allclose(
                pairs[0]["payload"]["rms"][-1],
                pairs[1]["payload"]["rms"][0],
                atol=1e-6,
            )
        for i in (0, 1):
            np.testing.assert_array_equal(
                np.asarray(
                    Image.open(
                        output
                        / "images"
                        / f"{split}/{seed}-ideal_pair/frame_{i}.png"
                    )
                ),
                np.asarray(
                    Image.open(
                        output
                        / "images"
                        / f"{split}/{seed}-reference/frame_{i}.png"
                    )
                ),
            )
    with pytest.raises(FileExistsError, match="File exists"):
        collect(study, output)


def test_deterministic_material_pairs(study: Study, tmp_path: Path) -> None:
    """Replaying an environment run preserves pixels, labels and commands."""
    study = replace(study, teachers=("ideal_pair",))
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        collect(study, output, splits=("train",))
    for directory in ("images", "vector_fields"):
        for path in (first / directory).rglob("*"):
            if path.is_file():
                assert (
                    path.read_bytes()
                    == (second / path.relative_to(first)).read_bytes()
                ), "Seeded camera and truth must reproduce across runs"
    frames = [
        np.asarray(
            Image.open(first / "images/train/10-ideal_pair" / f"frame_{i}.png")
        )
        for i in (0, 1)
    ]
    assert not np.array_equal(
        frames[0], frames[1]
    ), "Material particles move between exposures"


def test_invalid_selection_does_not_create_output(
    study: Study, tmp_path: Path
) -> None:
    """Reject unknown or repeated splits before opening the data directory."""
    for splits in (("typo",), ("train", "train"), ()):
        with pytest.raises(ValueError, match="split"):
            collect(study, tmp_path / "invalid", splits=splits)
    assert not (
        tmp_path / "invalid"
    ).exists(), "Invalid requests leave no partial run"


def test_nonfinite_channel_stops_collection(
    study: Study, tmp_path: Path
) -> None:
    """Physical failures stop the environment without marking completion."""
    study = replace(
        study,
        task=replace(study.task, initial_broad=1e20),
        teachers=("ideal_pair",),
    )
    output = tmp_path / "failed"
    with pytest.raises(FloatingPointError, match="Nonfinite flow"):
        collect(study, output, splits=("train",))
    assert not list(
        (output / "artifacts").rglob("complete_*.json")
    ), "Failed physics cannot produce a completed dataset"

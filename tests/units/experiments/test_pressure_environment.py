"""Causal image feedback through the pressure-channel environment."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from flowgames.sim_water_channel.pressure_channel import (
    Channel,
    ChannelConfig,
    pressure_channel_law,
)


def parameters():
    """Small channel with nonzero actuator lag and pressure loss."""
    return {
        "task": {
            "modes": 32,
            "local_count": 5,
            "dt": 0.01,
            "cadence": 0.02,
            "horizon": 0.04,
            "actuator_tau": 0.05,
            "quadratic_drag": 1.0,
        },
        "seed": 0,
        "image_size": 32,
        "particle_count": 100,
        "bounds": [12, 1.5, 1.5, 1.5, 1.5, 1.5],
        "action_topic": "force",
        "scene_topic": "scene",
    }


def test_material_displacements_and_causal_commands():
    """The first pair is unforced and the next follows its indexed command."""
    params = parameters()
    sensors, state = pressure_channel_law(params, {}, {}, {})
    first = sensors["scene"]
    model = Channel(ChannelConfig(**params["task"]))
    expected, displacement, _ = model.interval(
        model.initial(0), np.zeros(6), -0.02, model.schedule(0)
    )
    np.testing.assert_allclose(state["fluid"], expected)
    expected_dx = model.basis(first["particles0"][:, 1]) @ displacement
    np.testing.assert_allclose(
        first["particles1"][:, 0],
        (first["particles0"][:, 0] + expected_dx) % model.config.length,
    )
    np.testing.assert_array_equal(
        first["particles0"][:, 1], first["particles1"][:, 1]
    )
    assert first["step"] == 0, "Initial pair must precede the first action"
    sensors, following = pressure_channel_law(
        params, {"force": [0, -12, 0, 0, 0, 0, 0]}, sensors, state
    )
    assert (
        sensors["scene"]["step"] == 1
    ), "Exactly one pair per accepted command"
    assert (
        following["applied"][0] < 0
    ), "The bounded braking command must reach the plant"
    np.testing.assert_allclose(sensors["scene"]["rms"][0], first["rms"][-1])
    with pytest.raises(ValueError, match="next pair index"):
        pressure_channel_law(
            params, {"force": [0, -12, 0, 0, 0, 0, 0]}, sensors, following
        )
    with pytest.raises(ValueError, match="bounded forces"):
        pressure_channel_law(
            params, {"force": [1, -13, 0, 0, 0, 0, 0]}, sensors, following
        )


@pytest.mark.parametrize("stride", [1, 3])
def test_environment_records_and_resets(tmp_path: Path, stride: int):
    """Real processes use FlowGym DIS, record both episodes, and shut down."""
    config_dir = Path("src/experiments/pressure_channel/configs").resolve()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        raw = cast(
            dict[str, Any],
            OmegaConf.to_container(compose(config_name="water"), resolve=True),
        )
    raw["task"].update(parameters()["task"])
    raw["task"]["preparation"] = 0.02
    raw["task"]["horizon"] = 0.08
    raw["camera"]["size"] = 32
    raw["estimator"]["config"].update(
        levels=1, patch_size=5, patch_stride=4, grad_desc_iters=1
    )
    raw["seeds"] = [0, 10]
    raw["recording_stride"] = stride
    raw["output"] = str(tmp_path / "recording")
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(raw))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.pressure_channel.run",
            "--config-dir",
            str(tmp_path),
            "--config-name",
            "small",
        ],
        env={
            **os.environ,
            "FLOWGAMES_SIM": "true",
            "GOGGLES_SOCKET": str(tmp_path / "logger.sock"),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=150,
    )
    for seed in raw["seeds"]:
        folder = Path(raw["output"]) / str(seed)
        assert (
            folder / "artifacts/summary_4.json"
        ).is_file(), "Both seeded episodes must complete"
        frames = [
            np.asarray(Image.open(folder / f"images/frame_{i}.png"))
            for i in (range(5) if stride == 1 else [0, 1, 3, 4])
        ]
        assert all(
            f.shape == (32, 32) for f in frames
        ), "Record both exposures of each saved pair"
        events = [
            json.loads(line)
            for line in (folder / "log.jsonl").read_text().splitlines()
        ]
        rows = [
            e for e in events if e["kind"] == "metric" and "rms" in e["payload"]
        ]
        assert [e["step"] for e in rows] == [
            1,
            2,
            3,
            4,
        ], "Record a response to every command"
        for i in range(1, 5, stride):
            estimate = np.load(folder / f"vector_fields/estimate_{i}.npy")
            truth = np.load(folder / f"vector_fields/truth_{i}.npy")
            assert (
                estimate.shape == truth.shape == (32, 32, 2)
            ), "FlowGym and material truth must share the pixel grid"
            assert np.isfinite(estimate).all(), "DIS must compute finite flow"

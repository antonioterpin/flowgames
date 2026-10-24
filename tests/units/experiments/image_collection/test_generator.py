"""Offline waveform, cache and replay compatibility checks."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from experiments.image_collection.setup_v1 import generate_trajectory as module
from experiments.replay.shared.agents.replay.loader import load_trajectory


@pytest.fixture
def config(tmp_path):
    """Provide resolved waveform settings and an isolated cache."""
    cfg = OmegaConf.load(Path(module.__file__).parent / "configs/config.yaml")
    assert isinstance(cfg, DictConfig), "Configuration must be a mapping"
    del cfg.hydra
    cfg.trajectory.name = "alternating_ramps_10min"
    cfg.trajectory.parameters.prop_max_rpm = 200
    cfg.trajectory.parameters.amplitudes_rpm = [60, 60]
    cfg.trajectory.parameters.frequencies_hz = [0.1, 0.13]
    cfg.logging.results_root = str(tmp_path)
    return OmegaConf.to_container(cfg, resolve=True)


def test_cache_reuses_without_generation(config, monkeypatch):
    """Reuse matching metadata without rewriting the trajectory."""
    path = module.ensure_trajectory(config)
    assert (
        path.parent == Path(config["logging"]["results_root"]) / "trajectories"
    ), "Cache must live below the results root"
    before = path.stat().st_mtime_ns

    def unexpected(*args):
        pytest.fail("Compatible cache must not regenerate")

    monkeypatch.setattr(module, "generate", unexpected)
    assert (
        module.ensure_trajectory(config) == path
    ), "Cache must return the same path"
    assert (
        path.stat().st_mtime_ns == before
    ), "Cache must preserve modification time"


@pytest.mark.parametrize(
    "change",
    ["parameter", "name", "metadata"],
)
def test_cache_rejects_incompatible(config, change):
    """Reject cached trajectories with incompatible settings."""
    path = module.ensure_trajectory(config)
    if change == "parameter":
        config["trajectory"]["parameters"]["prop_max_rpm"] = 180
    elif change == "metadata":
        path.with_suffix(".metadata.json").unlink()
    else:
        config["motors"][0]["name"] = "renamed"
    with pytest.raises(ValueError, match="Incompatible trajectory"):
        module.ensure_trajectory(config)


def test_custom_motor_mapping_and_limits(config):
    """Preserve configured motor names and normalization limits."""
    for i, motor in enumerate(config["motors"]):
        motor.update(id=100 + i, name=f"motor_{i}", max_rpm=500 + i)
    p = config["trajectory"]["parameters"]
    p.update(effective_a=103, effective_b=102, prop_sign_a=1)
    commands = module.generate(p, config["motors"])
    path = module.ensure_trajectory(config)
    with np.load(path) as saved:
        assert saved.files == [
            m["name"] for m in config["motors"]
        ], "NPZ keys must match configured motor order"
        for name, values in commands.items():
            np.testing.assert_array_equal(saved[name], values)
    assert (
        commands["motor_0"][2250] == 200 / 500
    ), "Motor 0 must use its configured RPM scale"
    assert (
        abs(commands["motor_2"][2200]) == 0
    ), "Inactive cylinder must be suppressed in A"
    assert (
        abs(commands["motor_3"][6700]) == 0
    ), "Inactive cylinder must be suppressed in B"


@pytest.mark.parametrize(
    "problem", ["prop_limit", "cylinder_limit", "nan", "inf", "zero_limit"]
)
def test_invalid_commands(config, problem):
    """Reject nonfinite commands and unsafe normalization limits."""
    if problem == "prop_limit":
        config["motors"][0]["max_rpm"] = 199
    elif problem == "cylinder_limit":
        config["motors"][2]["max_rpm"] = 59
    elif problem == "zero_limit":
        config["motors"][0]["max_rpm"] = 0
    else:
        config["trajectory"]["parameters"]["prop_max_rpm"] = float(problem)
    with pytest.raises(
        ValueError, match="finite and within configured RPM limits"
    ):
        module.ensure_trajectory(config)


@pytest.mark.parametrize("command_hz", [None, 25])
def test_pacing(config, command_hz):
    """Preserve command pacing independently of image recording."""
    if command_hz is None:
        del config["execution"]["command_hz"]
    else:
        config["execution"]["command_hz"] = command_hz
    module.prepare_experiment(config)
    assert config["execution"]["command_hz"] == (
        30 if command_hz is None else 25
    ), "Command pacing must honor configuration"
    assert (
        config["recording"]["image_hz"] == 3
    ), "Recording must default to 3 Hz"


def test_unmodified_hydra_defaults(tmp_path):
    """Verify the full default physical waveform through preparation/replay."""
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(module.__file__).parent / "configs"),
    ):
        cfg = compose(config_name="config")
    raw = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    raw["logging"]["results_root"] = str(tmp_path)
    path = module.prepare_experiment(raw)
    p = raw["trajectory"]["parameters"]
    assert p["frequencies_hz"] == [1.1, 0.9], "Wrong sine frequencies"
    assert p["amplitudes_rpm"] == [300, 300], "Wrong amplitudes"
    assert raw["recording"]["image_hz"] == 3, "Wrong recording rate"
    assert raw["execution"]["n_episodes"] == 1, "Wrong episode count"
    assert raw["execution"]["command_hz"] == 30, "Wrong command rate"
    motors = raw["motors"]
    replay = load_trajectory(
        path, rate_hz=30, motor_names=tuple(m["name"] for m in motors)
    )
    assert replay.duration() == 600, "Wrong replay duration"
    assert raw["execution"]["duration_s"] == 600, "Wrong episode duration"
    t = np.arange(18001) / 30
    block = np.minimum((t / 150).astype(int), 3)
    triangle = 1 - abs(2 * (t - block * 150) / 150 - 1)
    prop = np.where(block % 2 == 0, -300, 300) * triangle
    x = np.clip((abs(prop) - 50) / 160, 0, 1)
    effective = np.where(block % 2 == 0, 2, 6)
    expected = {"prop_8": prop, "prop_20": -prop}
    for mid, frequency in ((2, 1.1), (6, 0.9)):
        expected[f"cyl_{mid}"] = (
            300
            * np.sin(2 * np.pi * frequency * t)
            * np.where(effective == mid, 1, 1 - 3 * x**2 + 2 * x**3)
        )
    with np.load(path) as saved:
        assert saved.files == list(expected), "Wrong NPZ keys/order"
    for motor in motors:
        np.testing.assert_allclose(
            replay.dense[motor["name"]] * motor["max_rpm"],
            expected[motor["name"]],
            atol=1e-9,
        )


def test_cache_rejects_modified_npz(config):
    """Matching parameters must not hide changed cached commands."""
    path = module.ensure_trajectory(config)
    np.savez(path, prop_8=np.zeros(18001))
    with pytest.raises(ValueError, match="Incompatible trajectory"):
        module.ensure_trajectory(config)

"""Software-only assembly and lifecycle checks; no hardware is launched."""

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import cv2
import goggles as gg
import numpy as np
import pytest
from goggles.types import Event
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from experiments.image_collection.setup_v1 import build_config as builder
from experiments.image_collection.setup_v1 import run, run_one
from experiments.image_collection.setup_v1.generate_trajectory import (
    prepare_experiment,
)
from experiments.image_collection.setup_v1.run_one import export_recording
from experiments.replay.shared.agents.replay import launch_replay_agent
from experiments.shared import experiment_lifecycle
from flowgames.vision import camera_launcher
from flowgames.vision.utils import input_checks, resolve_stream_controls


@pytest.fixture
def config(tmp_path):
    """Provide a short trajectory and hardware-free collection configuration."""
    path = tmp_path / "trajectory.npz"
    np.savez(
        path,
        **{
            name: np.zeros(21)
            for name in ("prop_8", "prop_20", "cyl_2", "cyl_6")
        },
    )
    cfg = OmegaConf.load(Path(builder.__file__).parent / "configs/config.yaml")
    assert isinstance(cfg, DictConfig), "Config must be a mapping"
    del cfg.hydra
    cfg.replay = {"trajectory_path": str(path), "rate_hz": 10}
    cfg.trajectory.parameters.block_seconds = 0.5
    cfg.trajectory.parameters.rate_hz = 20
    cfg.trajectory.parameters.prop_max_rpm = 100
    cfg.trajectory.parameters.amplitudes_rpm = [60, 60]
    cfg.execution.duration_s = 2
    cfg.execution.command_hz = 10
    cfg.logging.results_root = str(tmp_path / "logs")
    cfg.logging.wandb = False
    for motor in cfg.motors:
        motor.max_rpm = 150
    return cfg


def test_clock_and_motor_mapping(config):
    """Replay must follow the clock and configured motor order."""
    built = builder.build_configs(
        cast(dict[str, Any], OmegaConf.to_container(config, resolve=True)),
        "test",
    )
    assert (
        built["launcher_fns"]["launch_replay_agent"] is launch_replay_agent
    ), "Collection contract failed"
    replay = built["process_configs"]["replay"]["config"]
    assert replay["motor_ids"] == [
        8,
        20,
        2,
        6,
    ], "Wrong motor mapping"
    assert replay["motor_names"] == [
        "prop_8",
        "prop_20",
        "cyl_2",
        "cyl_6",
    ], "Wrong motor mapping"
    assert built["agents_config"].agents["replay"].obs_spec == [
        builder.CLOCK_TOPIC
    ], "Wrong observations"
    env = built["env_config"]
    assert env["clock"]["tick_hz"] == 10, "Wrong clock rate"
    assert env["max_episodes"] == 1, "Wrong episode count"
    assert env["max_steps_per_episode"] == 21, "Wrong step budget"
    assert env["reset_spec"][0][0][1].data["values"] == {
        str(mid): 0 for mid in (8, 20, 2, 6)
    }, "Wrong reset command"
    motors = built["process_configs"]["myactuator"]["config"]
    assert motors["log_feedback"], "Feedback logging disabled"
    assert motors["publish_feedback"], "Feedback publishing disabled"
    assert "torque" not in built["process_configs"], "Unexpected torque node"


def test_short_trajectory_rejected(config):
    """Reject trajectories shorter than the episode duration."""
    config.execution.duration_s = 3
    with pytest.raises(ValueError, match="cover duration"):
        builder.build_configs(
            cast(dict[str, Any], OmegaConf.to_container(config, resolve=True)),
            "test",
        )


def test_isolated_dispatch(config, monkeypatch):
    """Dispatch must isolate the run and allow ordered teardown."""
    calls = []
    monkeypatch.setattr(
        run, "run_resolved_config", lambda cfg, **kwargs: calls.append(kwargs)
    )
    run.dispatch(config)
    assert (
        calls[0]["run_one_module"]
        == "experiments.image_collection.setup_v1.run_one"
    ), "Wrong child module"
    assert calls[0]["grace_s"] >= 120, "Teardown grace too short"


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_command_rate_rejected(config, value):
    """Reject nonpositive and nonfinite command rates."""
    config.execution.command_hz = value
    with pytest.raises(ValueError, match="command_hz"):
        builder.build_configs(
            cast(dict[str, Any], OmegaConf.to_container(config, resolve=True)),
            "test",
        )


def test_nonfinite_trajectory_rejected(config):
    """Reject nonfinite trajectory samples before launch."""
    arrays = {
        name: np.zeros(21) for name in ("prop_8", "prop_20", "cyl_2", "cyl_6")
    }
    arrays["cyl_2"][1] = float("nan")
    np.savez(config.replay.trajectory_path, **arrays)
    with pytest.raises(ValueError, match="finite"):
        builder.build_configs(
            cast(dict[str, Any], OmegaConf.to_container(config, resolve=True)),
            "test",
        )


@pytest.mark.parametrize("viewer_enabled", [False, True])
def test_camera_only_even_with_estimator_overrides(config, viewer_enabled):
    """Camera-only controls must override estimator requests."""
    config.viewer.enabled = viewer_enabled
    config.vision = {
        "image_height": 256,
        "image_width": 256,
        "publish": {"flow": True, "seeding_density": True},
        "log": {"image": True, "flow": True, "seeding_density": True},
        "log_full_s": {"image": 1e-9, "flow": 0.01},
        "ff_estimator_config": {"estimator": "unused_estimator"},
        "image_display_shape": [32, 32],
    }
    built = builder.build_configs(
        cast(dict[str, Any], OmegaConf.to_container(config, resolve=True)),
        "test",
    )
    vision = built["process_configs"]["vision"]["config"]
    _, logs, full, active = resolve_stream_controls(vision)
    assert active == {
        "image": True,
        "flow": False,
        "seeding_density": False,
    }, "Estimator streams active"
    assert not any(logs.values()), "Statistics logging active"
    assert full == {
        "image": 1e-9,
        "flow": None,
    }, "Wrong full logging"
    assert vision["sampling_hz"]["image"] == 3.0, "Wrong image rate"
    estimator = vision["ff_estimator_config"]["estimator"]
    assert estimator == "unused_estimator", "Estimator config lost"
    assert "flow_topic" not in vision, "Unwired flow topic"
    assert vision["image_display_shape"] is None, "No preview-only resize"
    assert (vision["image_height"], vision["image_width"]) == (
        256,
        256,
    ), "Image output must be 256 by 256"
    assert (
        vision["camera_config"]
        == builder.load_vision_config(dict(config.vision))["camera_config"]
    ), "Acquisition configuration changed"
    assert not vision["preallocate"], "Preallocation enabled"
    # Check actual launcher validation against the camera-only network.
    runtime = dict(
        vision,
        name="vision",
        command_topic="/vision/cmd",
        info_topic="system.info",
    )
    input_checks(runtime, built["network_config"])
    if viewer_enabled:
        agent = built["agents_config"].agents["viewer"]
        assert agent.async_obs, "Viewer observations must be async"
        assert agent.async_actions, "Viewer actions must be async"
        viewer = built["process_configs"]["viewer"]["config"]["viewer_config"]
        kinds = [stream["kind"] for stream in viewer["streams"]]
        assert kinds == ["image"], "Wrong viewer streams"
        assert (
            "/vision/flow"
            not in built["agents_config"].agents["viewer"].obs_spec
        ), "Wrong observations"


def test_full_logging_saves_resized_images_and_zip(
    config, monkeypatch, tmp_path
):
    """Persist Goggles PNGs and verify export preserves resized pairs."""
    vision = builder.camera_only_config(
        dict(config.vision), config.recording.image_hz
    )
    first = np.full((904, 1156), 31, dtype=np.uint8)
    second = np.full_like(first, 173)
    pair = camera_launcher.ensure_shape(
        np.stack([first, second], axis=-1),
        target_height=vision["image_height"],
        target_width=vision["image_width"],
    )
    root = tmp_path / "recording"
    handler = gg.LocalStorageHandler(root)
    handler.open()
    step = 0

    def persist(**kwargs):
        """Pass launcher payloads to the real local storage handler."""
        nonlocal step
        step += 1
        handler.handle(
            Event(
                kind=kwargs["kind"],
                scope="flowgames.episode0.vision",
                payload=kwargs["value"],
                filepath=__file__,
                lineno=0,
                step=step,
                extra={"name": kwargs["prefix"]},
            )
        )

    monkeypatch.setattr(camera_launcher, "log_payload", persist)
    try:
        assert camera_launcher._log_full_payloads_if_due(
            stream="image",
            now=1.0,
            payloads=tuple(
                (pair[..., i], f"vision/image{i + 1}", "image")
                for i in range(2)
            ),
            full_log_periods={"image": vision["log_full_s"]["image"]},
            next_full_log={"image": 0.0},
        ), "Selected pair not logged"
    finally:
        handler.close()
    events = [
        json.loads(line)
        for line in (root / "log.jsonl").read_text().splitlines()
    ]
    assert [event["extra.name"] for event in events] == [
        "vision/image1",
        "vision/image2",
    ], "Both image channels must be recorded"
    source_bytes = []
    for event, intensity in zip(events, (31, 173)):
        data = (root / event["payload"]).read_bytes()
        image = cv2.imdecode(
            np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED
        )
        assert image is not None, "PNG decoding failed"
        assert image.shape == (256, 256), "Goggles saved the acquisition shape"
        assert np.all(image == intensity), "Pair channels were mixed"
        source_bytes.append(data)
    dataset = export_recording(
        root,
        Path(config.replay.trajectory_path),
        {
            "motor_ids": [8, 20, 2, 6],
            "max_actuation_speed": [350, 350, 300, 300],
        },
    )
    with zipfile.ZipFile(dataset) as archive:
        images = [name for name in archive.namelist() if name.endswith(".png")]
        assert len(images) == 2, "Exactly two PNGs must be exported"
        for name, original in zip(images, source_bytes):
            data = archive.read(name)
            assert data == original, "Export changed the recorded PNG"
    assert (
        first.shape == second.shape == (904, 1156)
    ), "Acquisition frames changed"


@pytest.mark.parametrize("hz", [0.5, 7.0])
def test_recording_rate_independent_of_control(config, hz):
    """Recording rate must remain independent of the control rate."""
    config.recording.image_hz = hz
    config.vision.sampling_hz = {"image": 90}
    config.vision.log_full_s = {"image": 99}
    built = builder.build_configs(
        cast(dict[str, Any], OmegaConf.to_container(config, resolve=True)),
        "test",
    )
    vision = built["process_configs"]["vision"]["config"]
    assert vision["sampling_hz"]["image"] == hz, "Wrong image rate"
    assert vision["log_full_s"]["image"] == 1e-9, "Wrong full logging"
    assert built["env_config"]["clock"]["tick_hz"] == 10, "Wrong clock rate"
    assert built["env_config"]["reset_spec"][1][0][1].data == {
        "duration": 5.0
    }, "Wrong reset command"


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_recording_rate(config, value):
    """Reject nonpositive and nonfinite image rates."""
    config.recording.image_hz = value
    with pytest.raises(ValueError, match=r"recording\.image_hz"):
        builder.build_configs(
            cast(dict[str, Any], OmegaConf.to_container(config, resolve=True)),
            "test",
        )


def test_hydra_overrides_and_paths(tmp_path, monkeypatch):
    """Honor Hydra overrides and resolve trajectory paths."""
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(builder.__file__).parent / "configs"),
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "trajectory.name=hydra_test",
                "trajectory.parameters.block_seconds=1",
                "trajectory.parameters.rate_hz=10",
                "recording.image_hz=2",
                "execution.n_episodes=1",
                "logging.results_root=" + str(tmp_path / "results"),
                "hydra.job.chdir=true",
            ],
        )
    monkeypatch.chdir(tmp_path)
    raw = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    path = prepare_experiment(raw)
    expected_path = tmp_path / "results/trajectories/hydra_test.npz"
    assert path == expected_path, "Wrong trajectory path"
    built = builder.build_configs(raw, "test")
    assert (
        built["process_configs"]["vision"]["config"]["sampling_hz"]["image"]
        == 2
    ), "Wrong image rate"
    assert raw["motors"][0]["max_rpm"] == 350, "Wrong motor mapping"


@pytest.mark.parametrize("interrupted", [False, True])
def test_export_follows_finalization(config, monkeypatch, interrupted):
    """Use the real shared lifecycle to verify finalization precedes export."""
    config.logging.wandb = not interrupted
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    calls = []
    monkeypatch.setattr(run_one, "preflight_ports", lambda ports: None)
    monkeypatch.setattr(run_one, "attach_console", lambda **kwargs: None)
    monkeypatch.setattr(run_one.gg, "attach", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_one.gg, "finish", lambda: calls.append("finish"))
    monkeypatch.setattr(
        experiment_lifecycle, "track_current_process", lambda *args: None
    )
    monkeypatch.setattr(
        experiment_lifecycle, "force_kill_spawned", lambda *args, **kwargs: None
    )

    def environment(**kwargs):
        env = kwargs["config"]
        assert env["use_wandb"] is (not interrupted), "Wrong W&B setting"
        snapshot = env["wandb_extras"]["collection_config"]
        saved = OmegaConf.load(
            next(Path(config.logging.results_root).glob("runs/*/config.yaml"))
        )
        assert OmegaConf.to_container(
            OmegaConf.create(snapshot)
        ) == OmegaConf.to_container(saved), "Snapshot lost settings"
        assert (
            snapshot["requested"]["execution"]["duration_s"] == 2
        ), "Wrong duration"
        assert (
            snapshot["requested"]["replay"]["rate_hz"] == 20
        ), "Replay not prepared"
        env["clock"]["tick_hz"] = 99
        kwargs["process_configs"]["replay"]["config"]["motor_ids"][0] = 999
        assert (
            snapshot["env_config"]["clock"]["tick_hz"] == 10
        ), "Snapshot shares clock"
        assert (
            snapshot["process_configs"]["replay"]["config"]["motor_ids"][0] == 8
        ), "Snapshot shares motor layout"
        kwargs["process_configs"]["replay"]["config"]["motor_ids"][0] = 8
        json.dumps(env, default=str)
        return SimpleNamespace(
            setup=lambda: None,
            wait_for_shutdown=wait,
            request_shutdown=lambda **kwargs: None,
        )

    def wait():
        calls.append("episode")
        if interrupted:
            raise KeyboardInterrupt
        return True

    monkeypatch.setattr(
        experiment_lifecycle,
        "FlowGamesEnvironment",
        environment,
    )

    def export(root, trajectory, motors):
        assert calls == ["episode", "finish"], "Export preceded finalization"
        assert trajectory.is_file(), "Missing executed trajectory"
        assert motors["motor_ids"] == [8, 20, 2, 6], "Wrong executed layout"
        calls.append("export")
        return root / "dataset.zip"

    monkeypatch.setattr(run_one, "export_recording", export)
    run_one.run_from_config(config)
    assert calls == ["episode", "finish", "export"], "Export was not called"
    assert list(
        Path(config.logging.results_root).glob("runs/*/config.yaml")
    ), "Run lost its original snapshot"


def test_no_export_when_log_finalization_fails(config, monkeypatch):
    """A lifecycle finalization error must leave recordings available."""
    monkeypatch.setattr(run_one, "preflight_ports", lambda ports: None)
    monkeypatch.setattr(run_one, "attach_console", lambda **kwargs: None)
    monkeypatch.setattr(run_one.gg, "attach", lambda *args, **kwargs: None)

    def lifecycle(**kwargs):
        raise OSError("log finalization failed")

    def unexpected(*args):
        pytest.fail("Export must not run when lifecycle finalization fails")

    monkeypatch.setattr(run_one, "run_flowgames_experiment", lifecycle)
    monkeypatch.setattr(run_one, "export_recording", unexpected)
    with pytest.raises(OSError, match="log finalization failed"):
        run_one.run_from_config(config)
    assert list(
        Path(config.logging.results_root).glob("runs/*/config.yaml")
    ), "Failed run lost its original snapshot"

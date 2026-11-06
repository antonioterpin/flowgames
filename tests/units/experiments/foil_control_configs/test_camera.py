"""Foil camera configuration tests."""

from __future__ import annotations

import pytest

from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
    build_network_config,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.shared.composition import load_shared_config
from flowgames.recording.config import RecordingConfig
from flowgames.recording.launcher import launch_recording
from flowgames.recording.network.config import NetworkRecordingConfig

from .support import (
    _PROPELLERS,
    _VIDEOS,
    _env_config,
    _netcam,
    _processes,
    _subscribers,
)


def test_the_camera_is_on_the_network_only_when_it_runs() -> None:
    """Off by default; on, it hears the environment's commands.

    Its info reaches the environment, and it publishes nothing else. Its
    name, network_camera, names its images' and videos' folders in a run.
    """
    assert (
        Nodes.NETWORK_CAMERA == "network_camera"
    ), f"The media's source: {Nodes.NETWORK_CAMERA}"
    assert (
        Nodes.NETWORK_CAMERA not in NETWORK_CONFIG.nodes
    ), "No camera by default"
    network = build_network_config(network_camera=True)

    assert (
        Nodes.NETWORK_CAMERA in network.nodes
    ), "With the camera, it is a node"
    assert _subscribers(Nodes.ENV, Topics.NETWORK_CAMERA_CMD, network) == [
        (Nodes.NETWORK_CAMERA, "on_cmd")
    ], "The environment's commands must reach the camera's on_cmd"
    assert set(network.get_publishers_for_node(Nodes.NETWORK_CAMERA)) == {
        Topics.INFO
    }, "The camera publishes its info only"
    assert _subscribers(Nodes.NETWORK_CAMERA, Topics.INFO, network) == [
        (Nodes.ENV, "on_info")
    ], "The camera's info must reach the environment"
    for node in (Nodes.FOIL, Nodes.LOADCELL, Nodes.PROPELLERS):
        assert node in network.nodes, f"{node} is still a node"


def test_the_environment_commands_the_camera_only_when_it_runs() -> None:
    """Its episode starts and stops reach it on its own topic."""
    assert (
        Nodes.NETWORK_CAMERA not in _env_config()["command_topics"]
    ), "No camera by default"
    assert (
        _env_config(network_camera=True)["command_topics"].get(
            Nodes.NETWORK_CAMERA
        )
        == Topics.NETWORK_CAMERA_CMD
    ), "With the camera, the environment commands it"


def test_the_camera_runs_as_a_recording_node_on_its_settings() -> None:
    """The recording process uses its own recording launcher."""
    assert Nodes.NETWORK_CAMERA not in _processes(), "No camera by default"
    netcam = _netcam("image")
    processes = build_process_configs(
        agent_type="ppo",
        agent_config={"policy": "MlpPolicy"},
        propellers=_PROPELLERS,
        network_camera=netcam,
    )

    network_camera = processes[Nodes.NETWORK_CAMERA]
    assert (
        network_camera["type"],
        network_camera["launch_fn_name"],
        network_camera["config"],
    ) == (
        "network_camera",
        "launch_recording",
        netcam,
    ), f"Got {network_camera}"
    assert (
        launcher_fns["launch_recording"] is launch_recording
    ), "The camera launcher must be registered"


def test_the_stream_config_is_independent_of_piv() -> None:
    """Stream configuration carries acquisition settings without PIV fields."""
    source = load_shared_config("camera_network")["camera_config"]
    config = NetworkRecordingConfig.from_config(source)
    assert (
        config.url == "srt://10.5.176.25:8500?latency=200000"
    ), "Keep the configured stream"
    assert (config.image_width, config.image_height) == (
        1280,
        720,
    ), "Keep snapshot dimensions"
    assert not {"camera_model", "triggered_mode", "sim_config"}.intersection(
        source
    ), "Recording has no PIV settings"


def test_image_mode_selects_episode_snapshots() -> None:
    """Snapshot scheduling uses recording settings."""
    config = _netcam("image")
    policy = RecordingConfig.from_config(config)
    assert policy.mode == "image", "Select snapshot acquisition"
    assert policy.capture_at_s == 30, "Capture at the requested episode time"
    assert not policy.required, "Optional capture remains the default"
    assert (
        config["camera_config"]["video_dir"] == ""
    ), "Snapshots do not record video"
    assert not {
        "sampling_hz",
        "log_full_at_s",
        "frames_per_grab",
        "gpu",
    }.intersection(config), "Keep PIV scheduling out of recording"


def test_video_mode_keeps_each_episodes_clip() -> None:
    """Video mode saves episode clips under videos/network_camera."""
    config = _netcam("video")
    assert (
        RecordingConfig.from_config(config).mode == "video"
    ), "Select packet recording"
    assert (
        config["camera_config"]["video_dir"] == _VIDEOS
    ), "Use the run's media folder"


@pytest.mark.parametrize("mode", ["image", "video"])
def test_the_recording_configuration_is_valid(mode: str) -> None:
    """Both modes validate independently of the vision launcher's checks."""
    config = _netcam(mode)
    RecordingConfig.from_config(config)
    NetworkRecordingConfig.from_config(config["camera_config"])


def test_an_unknown_camera_mode_is_refused() -> None:
    """Only image or video can select a recording backend."""
    with pytest.raises(ValueError, match="'image' or 'video'"):
        _netcam("photo")

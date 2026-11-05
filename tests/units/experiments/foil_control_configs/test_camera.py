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
from flowgames.vision.camera import NetworkCameraConfig
from flowgames.vision.camera_launcher import launch_camera
from flowgames.vision.utils import input_checks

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


def test_the_camera_runs_as_a_vision_node_on_its_settings() -> None:
    """The recording process uses the shared camera launcher."""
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
        "launch_camera",
        netcam,
    ), f"Got {network_camera}"
    assert (
        launcher_fns["launch_camera"] is launch_camera
    ), "The camera launcher must be registered"


def test_the_camera_model_file_is_the_setups_network_camera() -> None:
    """camera_network.yaml: the Pi's stream, its whole frame, greyscale."""
    network_camera = load_shared_config("camera_network")["camera_config"]

    config = NetworkCameraConfig.from_config(network_camera)
    assert (config.camera_model, config.url) == (
        "network",
        "srt://10.5.176.25:8500?latency=200000",
    ), f"The setup's camera over Wi-Fi, got {config}"
    assert (config.image_width, config.image_height) == (
        1280,
        720,
    ), f"The stream's whole frame, got {config}"
    assert config.frame_rate == 1, f"A frame a second, got {config}"
    assert network_camera["sim_config"]["image_shape"] == [
        144,
        256,
    ], "A small stand-in of the same shape for a simulated run"


def test_image_mode_keeps_one_full_frame_jpeg_an_episode() -> None:
    """One frame a grab, logged once an episode at capture_at_s, as JPEG.

    Nothing published, no video, out of W&B; a camera that is down at
    the start lets the run carry on; no GPU taken.
    """
    config = _netcam("image")

    network_camera = config["camera_config"]
    assert network_camera == {
        **load_shared_config("camera_network")["camera_config"],
        "video_dir": "",
    }, f"The camera model file's camera, no video: {network_camera}"
    assert {
        key: config[key]
        for key in (
            "frames_per_grab",
            "sampling_hz",
            "publish",
            "log_full_at_s",
            "log_full_format",
            "log_full_wandb",
            "first_image_optional",
            "gpu",
        )
    } == {
        "frames_per_grab": 1,
        "sampling_hz": {"image": 1.0},
        "publish": {"image": False},
        "log_full_at_s": {"image": 30.0},
        "log_full_format": "jpg",
        "log_full_wandb": False,
        "first_image_optional": True,
        "gpu": -1,
    }, f"Got {config}"


def test_video_mode_keeps_each_episodes_clip() -> None:
    """Video mode saves episode clips under videos/network_camera."""
    config = _netcam("video")

    assert (
        config["camera_config"]["video_dir"] == _VIDEOS
    ), f"Clips into the run's videos: {config['camera_config']}"
    assert "log_full_at_s" not in config, f"No episode image: {config}"
    assert config["log"] == {
        "image": True
    }, "The frames' statistics keep the node's image stream running"


@pytest.mark.parametrize("mode", ["image", "video"])
def test_the_camera_config_passes_the_vision_nodes_checks(mode: str) -> None:
    """With what the environment adds, the node accepts it on the network."""
    config = {
        **_netcam(mode),
        "name": Nodes.NETWORK_CAMERA,
        "command_topic": Topics.NETWORK_CAMERA_CMD,
        "info_topic": Topics.INFO,
    }

    input_checks(config, build_network_config(network_camera=True))


def test_an_unknown_camera_mode_is_refused() -> None:
    """Only image or video: anything else is a mistake, named."""
    with pytest.raises(ValueError, match="'image' or 'video'"):
        _netcam("photo")

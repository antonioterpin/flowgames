"""PIV and network recording cameras share a run without sharing settings."""

from tinyros import TinyNetworkConfig

from experiments.shared.node_configs import (
    load_network_camera_config,
    load_piv_camera_config,
)
from flowgames.vision.utils import input_checks


def test_piv_and_network_cameras_coexist() -> None:
    """Both independently configured nodes accept the same lifecycle bus."""
    piv = load_piv_camera_config(
        estimator="dis_jax",
        image_topic="piv_camera.images",
        flow_topic="piv_camera.flow",
    )
    recording = load_network_camera_config(
        mode="image",
        capture_at_s=3.0,
        video_dir="",
        camera_config={"url": "srt://recorder:8500", "frame_rate": 5},
    )
    nodes = {"environment": {"port": 21000, "host": "localhost"}}
    connections: dict = {"environment": {}}
    cameras = {"piv_camera": piv, "network_camera": recording}
    for port, (name, config) in enumerate(cameras.items(), start=21001):
        nodes[name] = {"port": port, "host": "localhost"}
        connections["environment"][f"{name}.command"] = [
            {"actor": name, "cb_name": "on_cmd"}
        ]
        connections[name] = {
            "system.info": [{"actor": "environment", "cb_name": "on_info"}]
        }
        config.update(
            name=name, command_topic=f"{name}.command", info_topic="system.info"
        )
    connections["piv_camera"].update(
        {"piv_camera.images": [], "piv_camera.flow": []}
    )
    network = TinyNetworkConfig.load_from_config(
        {"nodes": nodes, "connections": connections}
    )
    for config in cameras.values():
        input_checks(config, network)
    assert (
        piv["camera_config"]["camera_model"] == "optolution"
    ), "Keep PIV hardware"
    assert piv["frames_per_grab"] == 2, "Flow estimation retains paired frames"
    assert (
        recording["camera_config"]["camera_model"] == "network"
    ), "Use the stream"
    assert (
        recording["camera_config"]["url"] == "srt://recorder:8500"
    ), "Apply only its URL"
    assert recording["frames_per_grab"] == 1, "Recording uses single frames"
    assert recording["sampling_hz"] == {
        "image": 5.0
    }, "Use its independent rate"

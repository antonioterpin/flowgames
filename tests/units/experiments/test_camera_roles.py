"""PIV and network recording cameras share a run without sharing settings."""

from tinyros import TinyNetworkConfig

from experiments.shared.node_configs import (
    load_network_recording_config,
    load_vision_config,
)
from flowgames.recording.config import RecordingConfig
from flowgames.recording.network.config import NetworkRecordingConfig
from flowgames.vision.utils import input_checks


def test_piv_and_network_cameras_coexist() -> None:
    """Both independently configured nodes accept the same lifecycle bus."""
    piv = load_vision_config(
        estimator="dis_jax",
        image_topic="piv_camera.images",
        flow_topic="piv_camera.flow",
    )
    recording = load_network_recording_config(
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
    input_checks(piv, network)
    RecordingConfig.from_config(recording)
    NetworkRecordingConfig.from_config(recording["camera_config"])
    assert (
        piv["camera_config"]["camera_model"] == "optolution"
    ), "Keep PIV hardware"
    assert (
        recording["camera_config"]["url"] == "srt://recorder:8500"
    ), "Keep independent source settings"
    assert (
        recording["camera_config"]["frame_rate"] == 5
    ), "Keep independent snapshot pacing"
    assert (
        "ff_estimator_config" not in recording
    ), "Recording has no flow estimator"
    assert "mode" not in piv, "PIV has no recording policy"

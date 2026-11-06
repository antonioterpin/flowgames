"""Component configuration precedence and independent device instances."""

from pathlib import Path

import pytest
import yaml

from experiments.shared import composition
from experiments.shared.node_configs import load_vision_config


def test_component_overrides_follow_shared_and_local_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested overrides preserve defaults and can explicitly clear a value."""
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "component.yaml").write_text(
        "channel: 0\nsettings:\n  gain: 1\n  rate: 20\nlimit: 5\n"
    )
    local = tmp_path / "local.yaml"
    local.write_text("component:\n  channel: 1\n  settings:\n    rate: 40\n")
    monkeypatch.setattr(composition, "SHARED_CONFIG_DIR", shared)
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))

    resolved = composition.load_shared_config(
        "component",
        overrides={"channel": 2, "settings": {"gain": 3}, "limit": None},
    )

    assert resolved == {
        "channel": 2,
        "settings": {"gain": 3, "rate": 40},
        "limit": None,
    }, "Instance settings must win without losing local sibling settings"
    assert composition.load_shared_config("component") == {
        "channel": 1,
        "settings": {"gain": 1, "rate": 40},
        "limit": 5,
    }, "Overrides must not change defaults for another component"


def test_same_device_type_can_use_different_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local device-type default must not bind every instance to one bus."""
    local = tmp_path / "local.yaml"
    local.write_text("myactuator:\n  channel: 4\n  read_timeout_ms: 25\n")
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))

    first = composition.load_shared_config(
        "myactuator", overrides={"channel": 0}
    )
    second = composition.load_shared_config(
        "myactuator", overrides={"channel": 1}
    )

    assert (first["channel"], second["channel"]) == (
        0,
        1,
    ), "Each component must keep its own channel"
    assert (
        first["read_timeout_ms"] == second["read_timeout_ms"] == 25
    ), "Other local defaults still apply to both components"
    assert (
        composition.load_shared_config("myactuator")["channel"] == 4
    ), "An instance without an override must retain the local default"


def test_cylinder_camera_replaces_local_rectified_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the recorded camera geometry together over a newer calibration."""
    local = tmp_path / "local.yaml"
    local.write_text(
        "camera_optolution:\n  camera_config:\n"
        "    rectified_width: 512\n    rectified_height: 512\n"
    )
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    preset = yaml.safe_load(
        (
            composition.SHARED_CONFIG_DIR / "camera/cylinder_collection.yaml"
        ).read_text()
    )
    config = load_vision_config(
        estimator="dis_jax",
        image_topic="images",
        flow_topic="flow",
        overrides=preset["vision"],
    )["camera_config"]
    assert (config["rectified_width"], config["rectified_height"]) == (
        976,
        808,
    ), "A camera preset must replace unrelated local output dimensions."
    assert (config["image_width"], config["image_height"]) == (
        976,
        808,
    ), "A camera preset must retain its recorded acquisition dimensions."
    assert (
        config["homography"] == preset["vision"]["camera_config"]["homography"]
    ), "A camera preset must keep its matching homography."

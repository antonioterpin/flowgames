"""Component configuration precedence and independent device instances."""

from pathlib import Path

import pytest

from experiments.shared import composition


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

"""Tests for the ``patch_config_port`` helper of the detect-port tooling.

``patch_config_port`` rewrites the serial-port field of a hardware config
file in place. It must write the key its consumer actually reads
(``laser_port`` for ``Laser.from_config``, ``port`` for
``TorqueSensorConfig``), the rewritten YAML must still load through
``gg.load_configuration``, and header comments in the original file must
survive the round-trip. The JSON branch and the unsupported-extension
error are covered as well.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import goggles as gg
import pytest

from tests.hw_diagnostics.detect_port.utils import patch_config_port

REAL_TORQUE_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "experiments"
    / "shared"
    / "configs"
    / "torque_sensor.yaml"
)

NEW_PORT = "/dev/ttyUSB7"

LASER_YAML = """\
# Laser bench config for port-detection tests.
# The header comment must survive patching.
laser_port: /dev/ttyUSB0
laser_name: LDPS_ETH1
laser_baud_rate: 9600
"""


def test_patches_port_key_in_real_torque_sensor_yaml(tmp_path: Path) -> None:
    """Patching the repo torque-sensor YAML updates 'port' and reloads."""
    cfg = tmp_path / "torque_sensor.yaml"
    shutil.copy(REAL_TORQUE_CONFIG, cfg)

    patch_config_port(cfg, NEW_PORT, key="port")

    data = gg.load_configuration(str(cfg))
    assert (
        data["port"] == NEW_PORT
    ), f"Expected patched 'port' to be {NEW_PORT!r}, got {data['port']!r}"
    assert data["baud_rate"] == 38400, (
        "Sibling key 'baud_rate' should be untouched, got "
        f"{data['baud_rate']!r}"
    )
    assert (
        "PORT" not in data
    ), "Legacy uppercase 'PORT' key must not be written anymore"


def test_preserves_header_comments_in_yaml(tmp_path: Path) -> None:
    """Round-tripping a YAML config keeps its pre-existing comments."""
    cfg = tmp_path / "torque_sensor.yaml"
    shutil.copy(REAL_TORQUE_CONFIG, cfg)
    original_text = cfg.read_text(encoding="utf-8")
    header = "# Data interface of the GSV-3USB amplifier"
    assert (
        header in original_text
    ), "Precondition failed: the shared config lost its header comment"

    patch_config_port(cfg, NEW_PORT, key="port")

    patched_text = cfg.read_text(encoding="utf-8")
    assert (
        header in patched_text
    ), "Header comment was dropped by the YAML rewrite"


def test_patches_laser_port_key_in_laser_style_yaml(tmp_path: Path) -> None:
    """A laser-style YAML gets its 'laser_port' key patched, comments kept."""
    cfg = tmp_path / "laser.yaml"
    cfg.write_text(LASER_YAML, encoding="utf-8")

    patch_config_port(cfg, NEW_PORT, key="laser_port")

    data = gg.load_configuration(str(cfg))
    assert data["laser_port"] == NEW_PORT, (
        f"Expected patched 'laser_port' to be {NEW_PORT!r}, "
        f"got {data['laser_port']!r}"
    )
    assert data["laser_baud_rate"] == 9600, (
        "Sibling key 'laser_baud_rate' should be untouched, got "
        f"{data['laser_baud_rate']!r}"
    )
    patched_text = cfg.read_text(encoding="utf-8")
    assert (
        "# Laser bench config" in patched_text
    ), "Header comment was dropped by the YAML rewrite"


def test_patches_port_key_in_json_config(tmp_path: Path) -> None:
    """The JSON branch updates the requested key and keeps siblings."""
    cfg = tmp_path / "torque_sensor.json"
    cfg.write_text(
        json.dumps({"port": "/dev/ttyUSB0", "baud_rate": 38400}),
        encoding="utf-8",
    )

    patch_config_port(cfg, NEW_PORT, key="port")

    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert (
        data["port"] == NEW_PORT
    ), f"Expected patched 'port' to be {NEW_PORT!r}, got {data['port']!r}"
    assert data["baud_rate"] == 38400, (
        "Sibling key 'baud_rate' should be untouched, got "
        f"{data['baud_rate']!r}"
    )


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    """A config with an unsupported extension raises ValueError."""
    cfg = tmp_path / "config.toml"
    cfg.write_text("port = '/dev/ttyUSB0'\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported config extension"):
        patch_config_port(cfg, NEW_PORT, key="port")

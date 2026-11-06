"""Device configuration and selection keep unrelated backends unloaded."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_IMPORT_GUARD = """
import importlib.abc
import sys

class HardwareGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("flowgames.") and ".hw" in fullname:
            if not fullname.startswith(allowed_hardware):
                raise AssertionError(
                    f"Unrelated hardware backend imported: {fullname}"
                )

sys.meta_path.insert(0, HardwareGuard())
"""


@pytest.mark.parametrize(
    ("allowed_hardware", "code"),
    [
        pytest.param(
            "none",
            """
            from flowgames.actuation import get_actuator_config_from_dict
            from flowgames.loadcell.can.config import LoadCellConfig
            from flowgames.torque.gsv3.config import TorqueSensorConfig
            from flowgames.vision.optolution.config import TriggeredCameraConfig

            models = {
                "Apisqueen": {},
                "KSTX06plus": {"joint_nodes": [101, 102, 103]},
                "Maxon": {},
                "MultiElementWing": {},
                "MyActuator": {"motor_ids": [1]},
            }
            for model, settings in models.items():
                config = get_actuator_config_from_dict(
                    {"actuator_model": model, **settings}
                )
                assert config.actuator_model == model
            LoadCellConfig()
            TorqueSensorConfig()
            TriggeredCameraConfig()
            """,
            id="configuration",
        ),
        pytest.param(
            "none",
            """
            from flowgames import settings
            from flowgames.actuation import (
                get_actuator, get_actuator_config_from_dict,
            )
            from flowgames.loadcell.factory import get_load_cell
            from flowgames.loadcell.load_cell import LoadCellConfig
            from flowgames.torque.factory import get_torque_sensor
            from flowgames.torque.torque_sensor import TorqueSensorConfig

            settings.CHANNEL_RPC = None
            config = get_actuator_config_from_dict({"actuator_model": "Maxon"})
            actuator = get_actuator(config)
            sensor = get_torque_sensor(TorqueSensorConfig())
            load_cell = get_load_cell(LoadCellConfig())
            assert actuator.hw is False
            assert sensor.hw is False
            actuator.stop()
            sensor.stop()
            load_cell.close()
            """,
            id="simulation",
        ),
        *[
            pytest.param(
                "none",
                f"""
                from flowgames import settings
                from flowgames.actuation import (
                    get_actuator, get_actuator_config_from_dict,
                )

                settings.CHANNEL_RPC = None
                config = get_actuator_config_from_dict({config!r})
                actuator = get_actuator(config)
                try:
                    assert actuator.hw is False
                    actuator.apply({{0: 0.0}})
                finally:
                    actuator.stop()
                """,
                id=f"simulation-{model}",
            )
            for model, config in [
                ("Apisqueen", {"actuator_model": "Apisqueen"}),
                (
                    "KSTX06plus",
                    {
                        "actuator_model": "KSTX06plus",
                        "joint_nodes": [101, 102, 103, 104, 105, 106, 107],
                        "actuation_mode": "position",
                    },
                ),
                ("Maxon", {"actuator_model": "Maxon"}),
                ("MultiElementWing", {"actuator_model": "MultiElementWing"}),
                (
                    "MyActuator",
                    {"actuator_model": "MyActuator", "motor_ids": [1]},
                ),
            ]
        ],
        *[
            pytest.param(
                f"flowgames.actuation.{model.lower()}.hw",
                f"""
                from flowgames.actuation.factory import get_actuator_class

                cls = get_actuator_class({model!r}, hardware=True)
                assert cls.hw is True
                """,
                id=f"hardware-selection-{model}",
            )
            for model in (
                "Apisqueen",
                "KSTX06plus",
                "Maxon",
                "MultiElementWing",
                "MyActuator",
            )
        ],
        *[
            pytest.param(
                f"flowgames.actuation.{name}.hw",
                f"""
                from flowgames.dashboard.wiring import actuator_cls

                cls = actuator_cls({name!r})
                assert cls.__module__.startswith(allowed_hardware)
                """,
                id=f"dashboard-selection-{name}",
            )
            for name in ("apisqueen", "maxon", "myactuator")
        ],
        pytest.param(
            "flowgames.actuation.apisqueen.hw",
            """
            from flowgames.actuation import actuator_launcher
            from flowgames.actuation.apisqueen.hw import ActuatorApisqueen

            actuator_launcher.RUN_ON_HARDWARE = True
            ActuatorApisqueen.detect_port = classmethod(
                lambda cls: ["/dev/fake"]
            )
            config = {"actuator_model": "Apisqueen", "detect_port": True}
            actuator_launcher._resolve_actuator_port(config)
            assert config["port"] == "/dev/fake"
            """,
            id="selected-device-discovery",
        ),
    ],
)
def test_backend_imports_are_isolated(
    allowed_hardware: str, code: str, tmp_path: Path
) -> None:
    """Run fresh imports so the rest of the test suite cannot hide coupling."""
    script = (
        f"allowed_hardware = {allowed_hardware!r}\n"
        + _IMPORT_GUARD
        + textwrap.dedent(code)
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(_ROOT / "src"),
            "FLOWGAMES_SIM": "true",
            "GOGGLES_SOCKET": str(tmp_path / "backend-imports.sock"),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

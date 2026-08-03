"""Serial-port allocation checks for the viewer-demo hardware setups.

The rig's serial devices share one ``/dev/tty*`` namespace and renumber across
replugs, so a component that keeps a hard-coded ``port`` must also ask its
launcher to resolve the device by USB identity. Otherwise two nodes race for
the same path and whichever opens second fails at startup.
"""

from __future__ import annotations

from typing import Any

import pytest

from experiments.viewer_demo.setup_v0 import components as v0


def _v0_hardware_device_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, dict[str, Any]]:
    """Return the v0 configs that open a serial device on hardware."""
    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", True)
    return {
        "torque": v0._torque_config(),
        "maxon": v0._maxon_config(),
        "apisqueen": v0._apisqueen_config(),
    }


def test_v0_hardware_serial_ports_are_not_double_booked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No two v0 nodes may fall back to the same serial device path.

    The GSV-3USB torque amplifier and the Maxon EPOS are both FTDI devices in
    the ``/dev/ttyUSB*`` namespace and both carry ``/dev/ttyUSB0`` as their
    fallback. A config may keep a colliding fallback only if it also sets
    ``detect_port``, which makes its launcher resolve the real device by USB
    identity before the node opens it.
    """
    configs = _v0_hardware_device_configs(monkeypatch)

    owner_of_port: dict[str, str] = {}
    for name, config in configs.items():
        port = config.get("port")
        if port is None or config.get("detect_port"):
            continue  # nothing to open, or resolved by USB identity at launch
        assert port not in owner_of_port, (
            f"'{name}' and '{owner_of_port[port]}' both hard-code {port} "
            "without detect_port; the node that opens it second fails on "
            "hardware."
        )
        owner_of_port[port] = name


@pytest.mark.parametrize("component", ["torque", "maxon", "apisqueen"])
def test_v0_hardware_serial_devices_keep_a_fallback_port(
    component: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto-detection never removes the explicit port fallback.

    ``detect_port`` is a hardware-only hint; the literal ``port`` stays as the
    value used in sim and on a rig where detection is unavailable.
    """
    config = _v0_hardware_device_configs(monkeypatch)[component]
    assert config.get("port"), (
        f"'{component}' must keep an explicit port fallback alongside "
        "detect_port."
    )


def test_v0_maxon_addresses_the_epos_by_its_own_port_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The EPOS2 is addressed by D2XX port name, not through the tty layer.

    ``ActuatorMaxon.detect_port`` enumerates serial ports, and the EPOS2 has
    no ``/dev/ttyUSB*`` node, so requesting detection resolves nothing and
    ``_resolve_actuator_port`` raises on hardware.
    """
    config = _v0_hardware_device_configs(monkeypatch)["maxon"]

    assert not config.get(
        "detect_port"
    ), "the Maxon must not request serial-port detection."
    assert not str(config["port"]).startswith(
        "/dev/"
    ), f"the Maxon port must be an EPOS port name; got {config['port']!r}."

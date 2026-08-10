"""Serial-port allocation checks for the viewer-demo hardware setups.

The tabletop water channel's serial devices share one ``/dev/tty*``
namespace and renumber across replugs, so a component that keeps a
hard-coded ``port`` must also ask its launcher to resolve the device by
USB identity. Otherwise two nodes race for the same path and whichever
opens second fails at startup.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.viewer_demo.setup_v0 import components as v0


def _v0_device_configs() -> dict[str, dict[str, Any]]:
    """Return the v0 configs that open a serial device on hardware.

    The configs are backend-independent; the hardware backend is the one
    that opens the serial device the keys describe.
    """
    with initialize_config_module(
        config_module="experiments.viewer_demo.setup_v0.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict), "the demo config must be a mapping"
    built = {
        spec.name: spec.config
        for spec in v0.build_components(cast(dict[str, Any], resolved))
    }
    return {
        "torque": built[v0.TORQUE],
        "maxon": built[v0.MAXON],
        "apisqueen": built[v0.APISQUEEN],
    }


def test_v0_hardware_serial_ports_are_not_double_booked() -> None:
    """No two v0 nodes may fall back to the same serial device path.

    The GSV-3USB torque amplifier and the Maxon EPOS are both FTDI devices in
    the ``/dev/ttyUSB*`` namespace and both carry ``/dev/ttyUSB0`` as their
    fallback. A config may keep a colliding fallback only if it also sets
    ``detect_port``, which makes its launcher resolve the real device by USB
    identity before the node opens it.
    """
    configs = _v0_device_configs()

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
def test_v0_serial_devices_resolve_by_detection_or_port(
    component: str,
) -> None:
    """Every serial device has a way to find itself.

    A device either detects by USB identity at launch or states a port.
    The renumbering devices detect, with their machine's fallback port in
    ``local.yaml``; the Maxon states the tty path the actuator maps to
    the EPOS enumeration index.
    """
    config = _v0_device_configs()[component]
    assert config.get("detect_port") or config.get(
        "port"
    ), f"'{component}' must detect its device or state a port."


def test_v0_maxon_keeps_the_tty_to_epos_mapping() -> None:
    """The Maxon relies on the tty-to-EPOS-index mapping, undetected.

    The EPOS library addresses FTDI adapters by its own enumeration index
    (``USB0``), which the actuator derives from the configured tty path.
    Port detection picks a tty path whose number need not match that
    index, so it must stay off for this device (see
    docs/hw_diagnostics/maxon-actuation.md).
    """
    config = _v0_device_configs()["maxon"]

    assert not config.get(
        "detect_port"
    ), "the Maxon must not detect its port; detection breaks the mapping"
    assert str(config["port"]).startswith(
        "/dev/tty"
    ), f"the Maxon port is a tty path the actuator maps; got {config['port']!r}"

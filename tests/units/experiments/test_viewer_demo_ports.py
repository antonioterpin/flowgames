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
def test_v0_hardware_serial_devices_keep_a_fallback_port(
    component: str,
) -> None:
    """Auto-detection never removes the explicit port fallback.

    ``detect_port`` is resolved by the launcher on hardware only; the
    literal ``port`` stays as the value used where detection is
    unavailable.
    """
    config = _v0_device_configs()[component]
    assert config.get("port"), (
        f"'{component}' must keep an explicit port fallback alongside "
        "detect_port."
    )


def test_v0_maxon_addresses_the_epos_by_its_own_port_name() -> None:
    """The Maxon port is an EPOS port name, not a device path.

    The EPOS2 is addressed over D2XX and has no ``/dev/tty*`` node, so a
    device path here resolves to an invalid EPOS port whenever the library's
    enumeration index and the kernel's differ.
    """
    config = _v0_device_configs()["maxon"]

    assert not str(config["port"]).startswith(
        "/dev/"
    ), f"the Maxon port must be an EPOS port name; got {config['port']!r}."

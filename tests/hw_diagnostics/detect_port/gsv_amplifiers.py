"""List the connected GSV-3USB torque amplifiers: serial number + data port.

One ``serial data-port`` line per physical amplifier. Enumeration only -- no
port is ever opened -- so it is safe to run while a sensor is in use. This
is the discovery step for ``dashboard.torque.sensors[*].serial`` in
``local.yaml`` (see docs/hw_diagnostics/local-config.md) and for the
serial-number -> data-port mapping of the two-sensor checks in
docs/guides/manual-testing.md.

Usage:
  uv run python -m tests.hw_diagnostics.detect_port.gsv_amplifiers

Give each concurrent goggles process its own socket to avoid cross-talk,
e.g. ``GOGGLES_SOCKET=/run/user/$UID/gg-detect.sock``.
"""

from __future__ import annotations

import argparse

import goggles as gg

from flowgames.logging import attach_console
from flowgames.torque.gsv3.hw.sensor import TorqueSensorGSV

logger = gg.get_logger(
    "flowgames.hw_diagnostics.detect_port.gsv_amplifiers",
    scope="flowgames.hw_diagnostics.detect_port.gsv_amplifiers",
    with_metrics=True,
)

_emit = logger.info


def run() -> int:
    """Print one ``serial data-port`` line per connected amplifier.

    Returns:
        0 when at least one amplifier is listed, 1 when none is connected.
    """
    amplifiers = TorqueSensorGSV.list_amplifiers()
    if not amplifiers:
        _emit(
            "No GSV-3USB amplifier detected. Check cabling and that the "
            "device enumerates under /dev/ttyUSB* (lsusb: FTDI 0403:6010)."
        )
        return 1
    for amplifier in amplifiers:
        _emit(f"{amplifier.serial_number} {amplifier.device}")
    return 0


def main() -> int:
    """Run the listing and flush goggles."""
    argparse.ArgumentParser(
        description=(
            "List GSV amplifier serial numbers and data ports; "
            "no port is opened."
        )
    ).parse_args()
    attach_console()
    code = run()
    gg.finish()
    return code


if __name__ == "__main__":
    raise SystemExit(main())

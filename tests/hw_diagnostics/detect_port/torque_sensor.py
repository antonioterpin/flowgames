"""Detect the GSV-3 torque sensor port and optionally patch a config file.

Usage:
  uv run python -m tests.hw_diagnostics.detect_port.torque_sensor
  uv run python -m tests.hw_diagnostics.detect_port.torque_sensor \
      --config path/to/config.yaml

Give each concurrent goggles process its own socket to avoid cross-talk,
e.g. ``GOGGLES_SOCKET=/run/user/$UID/gg-detect.sock`` (there is no
``GOGGLES_PORT`` knob; only ``GOGGLES_SOCKET`` isolates).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import goggles as gg

from flowgames.torque.hw.gsv3 import TorqueSensorGSV
from tests.hw_diagnostics.detect_port.utils import (
    detect_first_port,
    patch_config_port,
)

logger = gg.get_logger(
    "flowgames.hw_diagnostics.detect_port.torque_sensor",
    scope="flowgames.hw_diagnostics.detect_port.torque_sensor",
    with_metrics=True,
)

gg.attach(
    gg.ConsoleHandler(
        name="flowgames.console",
        level=gg.INFO,
    ),
    scopes=["flowgames"],
)


def main() -> int:
    """Detect the torque sensor port and optionally patch a config file."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Optional path to a YAML/JSON config file. If provided, "
            "overwrites its 'port' field."
        ),
    )
    args = parser.parse_args()

    port = detect_first_port(TorqueSensorGSV)
    logger.info(f"Detected torque sensor port: {port}")

    if args.config:
        cfg_path = Path(args.config).expanduser().resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")

        patch_config_port(cfg_path, port)
        logger.info(f"Updated config: {cfg_path} (port={port})")

    gg.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

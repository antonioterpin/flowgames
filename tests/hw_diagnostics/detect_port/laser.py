"""Detect the USB serial port for the laser and optionally patch a config file.

WARNING: This detection can fail when both the laser and maxon motor are
enumerated on the same USB port (typically USB0). In such cases, manually
setting both configs to use USB0 still works correctly for running experiments,
even if this detection test fails.

Usage:
  GOGGLES_SOCKET=/run/user/$UID/gg-9521.sock \
    uv run python -m tests.hw_diagnostics.detect_port.laser
  GOGGLES_SOCKET=/run/user/$UID/gg-9521.sock \
    uv run python -m tests.hw_diagnostics.detect_port.laser \
    --config path/to/config.yaml
  GOGGLES_SOCKET=/run/user/$UID/gg-9521.sock \
    uv run python -m tests.hw_diagnostics.detect_port.laser \
    --config path/to/config.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import goggles as gg

from flowgames.vision.hw.laser import Laser
from tests.hw_diagnostics.detect_port.utils import (
    detect_first_port,
    patch_config_port,
)

logger = gg.get_logger(
    "flowgames.hw_diagnostics.detect_port.laser",
    scope="flowgames.hw_diagnostics.detect_port.laser",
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
    """Detect the laser port and optionally patch a config file."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Optional path to a YAML/JSON config file. If provided, "
            "overwrites its 'laser_port' field."
        ),
    )
    args = parser.parse_args()

    port = detect_first_port(Laser)
    logger.info(f"Detected laser port: {port}")

    if args.config:
        cfg_path = Path(args.config).expanduser().resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")

        patch_config_port(cfg_path, port, key="laser_port")
        logger.info(f"Updated config: {cfg_path} (laser_port={port})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

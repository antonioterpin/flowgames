"""Run the setup-v1 viewer demo on sim or hardware.

Every component node runs on the bus under a ``FlowGamesEnvironment`` while one
sine agent commands the MyActuator motors laid out by ``configs/motors.yaml``
(active cylinders + propellers; ``--cylinders N`` selects the count);
``--viewer`` taps the bus into the browser viewer. ``FLOWGAMES_SIM`` selects
the backend -- the command is identical:

    # sim (no hardware touched)
    FLOWGAMES_SIM=true uv run python -m \
        experiments.viewer_demo.setup_v1.run --viewer

    # hardware
    uv run python -m experiments.viewer_demo.setup_v1.run --viewer
"""

from __future__ import annotations

import os

# JAX (pulled in by the camera + flow estimator) must not pre-allocate the GPU;
# set before anything imports jax. Each component process also sets this.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse

from experiments.viewer_demo.common import run_demo
from experiments.viewer_demo.setup_v1.components import (
    build_agents,
    build_components,
    build_viewer_config,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="FlowGames setup-v1 viewer demo."
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Tap the bus into the browser viewer (auto-wires the node).",
    )
    parser.add_argument(
        "--cylinders",
        type=int,
        default=None,
        help=(
            "Active cylinder count (first N of the table in "
            "configs/motors.yaml); default: the configured value."
        ),
    )
    parser.add_argument(
        "--topic-hz",
        type=float,
        default=None,
        help=(
            "Run every publisher and the agent loop at this rate (sim "
            "rate-stress, e.g. 100) instead of the pipeline rate in "
            "configs/rates.yaml; the viewer pull rate is raised to match."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Build the v1 component list and run the demo until interrupted."""
    args = parse_args()
    run_demo(
        build_components(cylinders=args.cylinders, topic_hz=args.topic_hz),
        build_agents(cylinders=args.cylinders, topic_hz=args.topic_hz),
        viewer_config=(
            build_viewer_config(
                cylinders=args.cylinders, topic_hz=args.topic_hz
            )
            if args.viewer
            else None
        ),
        experiment="viewer_demo_v1",
    )


if __name__ == "__main__":
    main()

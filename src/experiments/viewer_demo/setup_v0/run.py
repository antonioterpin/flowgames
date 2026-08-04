"""Run the setup-v0 viewer demo on sim or hardware.

Every component node runs on the bus under a ``FlowGamesEnvironment`` while a
sine agent commands the Maxon; ``--viewer`` taps the bus into the browser
viewer. ``FLOWGAMES_SIM`` selects the backend -- the command is identical:

    # sim (no hardware touched)
    FLOWGAMES_SIM=true uv run python -m \
        experiments.viewer_demo.setup_v0.run --viewer

    # hardware
    uv run python -m experiments.viewer_demo.setup_v0.run --viewer
"""

from __future__ import annotations

import os

# JAX (pulled in by the camera + flow estimator) must not pre-allocate the GPU;
# set before anything imports jax. Each component process also sets this.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse

from experiments.viewer_demo.common import run_demo
from experiments.viewer_demo.setup_v0.components import (
    build_agents,
    build_components,
    build_viewer_config,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="FlowGames setup-v0 viewer demo."
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Tap the bus into the browser viewer (auto-wires the node).",
    )
    parser.add_argument(
        "--topic-hz",
        type=float,
        default=None,
        help=(
            "Run every publisher at this rate (sim rate-stress, e.g. 100); "
            "the viewer pull rate is raised to match. The flow rate then "
            "shows what the configured estimator sustains at that demand."
        ),
    )
    parser.add_argument(
        "--ground-truth-flow",
        action="store_true",
        help=(
            "Publish the sim camera's known flow instead of estimating it "
            "(zero latency), so a rate-stress run measures the pipeline "
            "rather than estimation compute. Sim only."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Build the v0 component list and run the demo until interrupted."""
    args = parse_args()
    run_demo(
        build_components(
            topic_hz=args.topic_hz,
            ground_truth_flow=args.ground_truth_flow,
        ),
        build_agents(),
        viewer_config=(
            build_viewer_config(topic_hz=args.topic_hz) if args.viewer else None
        ),
    )


if __name__ == "__main__":
    main()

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
import sys

from experiments.viewer_demo.common import run_demo
from experiments.viewer_demo.common.timing_check import (
    check_timing,
    format_report,
)
from experiments.viewer_demo.setup_v0.components import (
    build_agents,
    build_components,
    build_viewer_config,
    expected_timing,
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
            "Override the 100 Hz sim default for every publisher; "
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
    parser.add_argument(
        "--log-full-s",
        type=float,
        default=None,
        help=(
            "Capture period (seconds) for the PIV pair and the flow "
            "estimate: the camera node periodically emits the raw payloads "
            "through goggles, so they land in the run's local log (and, "
            "with FLOWGAMES_USE_WANDB, in W&B). 0 disables."
        ),
    )
    parser.add_argument(
        "--timing-test",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Run for this many seconds, then check every publisher's "
            "measured cadence (timing/*/dt_pub_* medians) against the "
            "configured rates and exit non-zero on a mismatch."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Build the v0 component list and run the demo until interrupted."""
    args = parse_args()
    results_dir = run_demo(
        build_components(
            topic_hz=args.topic_hz,
            ground_truth_flow=args.ground_truth_flow,
            log_full_s=args.log_full_s,
        ),
        build_agents(topic_hz=args.topic_hz),
        viewer_config=(
            build_viewer_config(topic_hz=args.topic_hz) if args.viewer else None
        ),
        run_seconds=args.timing_test,
    )
    if args.timing_test is not None:
        verdicts = check_timing(
            results_dir,
            expected_timing(topic_hz=args.topic_hz),
            run_seconds=args.timing_test,
        )
        print(format_report(verdicts))
        sys.exit(0 if all(v.ok for v in verdicts) else 1)


if __name__ == "__main__":
    main()

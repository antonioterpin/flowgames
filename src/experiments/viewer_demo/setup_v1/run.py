"""Run the setup-v1 viewer demo on sim or hardware.

Every component node runs on the bus under a ``FlowGamesEnvironment`` while one
sine agent commands the MyActuator motors laid out by ``configs/motors.yaml``
(active cylinders + propellers; ``--cylinders N`` selects the count, and
``--cylinder-ids``/``--propeller-ids`` drive explicit CAN ids when the bus
does not match the checked-in table); ``--viewer`` taps the bus into the
browser viewer. ``FLOWGAMES_SIM`` selects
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
import sys

from experiments.viewer_demo.common import run_demo
from experiments.viewer_demo.common.timing_check import (
    check_timing,
    format_report,
)
from experiments.viewer_demo.setup_v1.components import (
    build_agents,
    build_components,
    build_viewer_config,
    expected_timing,
)


def _ids(text: str) -> list[int]:
    """Parse a comma-separated CAN id list (e.g. ``2,5,7``)."""
    try:
        return [int(part) for part in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integer ids, got {text!r}"
        ) from exc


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
            "Active cylinder count (first N of the cylinder table -- "
            "configs/motors.yaml, or --cylinder-ids when given); "
            "default: the configured value."
        ),
    )
    parser.add_argument(
        "--cylinder-ids",
        type=_ids,
        default=None,
        metavar="ID[,ID...]",
        help=(
            "Drive these cylinder CAN ids (e.g. 2,5,7) instead of the "
            "table in configs/motors.yaml; the sinusoid frequencies are "
            "assigned to them by position from the configured table."
        ),
    )
    parser.add_argument(
        "--propeller-ids",
        type=_ids,
        default=None,
        metavar="ID[,ID...]",
        help=(
            "Drive these propeller CAN ids instead of the configured "
            "ones (see configs/motors.yaml)."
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
    """Build the v1 component list and run the demo until interrupted."""
    args = parse_args()
    layout = {
        "cylinders": args.cylinders,
        "cylinder_ids": args.cylinder_ids,
        "propeller_ids": args.propeller_ids,
    }
    results_dir = run_demo(
        build_components(
            topic_hz=args.topic_hz,
            ground_truth_flow=args.ground_truth_flow,
            log_full_s=args.log_full_s,
            **layout,
        ),
        build_agents(topic_hz=args.topic_hz, **layout),
        viewer_config=(
            build_viewer_config(topic_hz=args.topic_hz, **layout)
            if args.viewer
            else None
        ),
        experiment="viewer_demo_v1",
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

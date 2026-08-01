"""Subprocess entry for the soak tests: the setup-v1 demo with episode knobs.

Episodic: ``--episodes 5 --steps-per-episode 1800 --gap-s 60`` runs five
~60s episodes (at the default 30Hz agent rate) with a 60s env-local sleep
between them, then the env shuts itself down. Continuing: ``--episodes 0``
runs a single unbounded episode until SIGINT.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from experiments.viewer_demo.common import run_demo
from experiments.viewer_demo.setup_v1.components import (
    build_agents,
    build_components,
)


def main() -> None:
    """Run the demo with the requested episode structure."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    ap.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="number of episodes (0 = one unbounded episode)",
    )
    ap.add_argument("--steps-per-episode", type=int, default=1800)
    ap.add_argument(
        "--gap-s",
        type=float,
        default=60.0,
        help="env-local sleep between episodes (seconds)",
    )
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument(
        "--run-name",
        default=None,
        help="results dir name (results/viewer_demo/<run-name>)",
    )
    args = ap.parse_args()

    episodic = args.episodes > 0
    reset_spec = None
    if episodic and args.gap_s > 0:
        reset_spec = [
            [("env", {"command": "sleep", "data": {"duration": args.gap_s}})]
        ]

    viewer_cfg = None
    if args.viewer:
        viewer_cfg = os.path.join(
            os.path.dirname(__file__),
            "../../src/experiments/viewer_demo/setup_v1/configs/viewer.yaml",
        )

    run_demo(
        build_components(),
        build_agents(),
        viewer_config=viewer_cfg,
        experiment="soak",
        training_run_name=args.run_name,
        max_episodes=args.episodes if episodic else None,
        max_steps_per_episode=args.steps_per_episode if episodic else None,
        reset_spec=reset_spec,
    )


if __name__ == "__main__":
    main()

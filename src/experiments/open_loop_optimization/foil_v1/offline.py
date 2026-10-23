r"""Run the foil's BEACON campaign offline, against the ``foil_force`` law.

Every pose is scored with the law at the given water speed (NeuralFoil,
the ``sim-foil`` extra); the campaign writes ``trials.jsonl`` as it goes
and ends with the boundary of what it measured (see
``shared/boundary.py``). Settings left out keep the campaign's defaults.

Usage:

.. code-block:: console

    $ uv run --extra beacon --extra sim-foil python -m \
        experiments.open_loop_optimization.foil_v1.offline \
        [--budget 500] [--seed 0] [--out DIR]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from experiments.foil_control.setup_v1 import optimum
from experiments.open_loop_optimization.foil_v1 import campaign
from experiments.open_loop_optimization.shared.boundary import (
    find_boundary,
    polygon_area,
    write_boundary_report,
)
from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    Params,
    TeamScores,
)
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
)

_RESULTS = Path("results/experiments/open_loop_optimization/foil_beacon")
# Command-line flags that override a BEACON setting of the same name.
_SETTINGS = (
    "budget",
    "init_size",
    "candidate_pool_size",
    "novelty_k",
    "gp_n_iter",
    "seed",
)


def _reporting(evaluator: Evaluator, budget: int) -> Evaluator:
    """The evaluator, printing one line per pose as it is scored.

    Args:
        evaluator: The evaluator to wrap.
        budget: The campaign's budget, for the count.

    Returns:
        The same evaluator, reporting.
    """
    start = time.monotonic()
    count = 0

    def evaluate(params: Params) -> TeamScores:
        nonlocal count
        scores = evaluator(params)
        count += 1
        print(
            f"[beacon] {count}/{budget}: lift {scores['lift_mn']:.1f} mN, "
            f"drag {scores['drag_mn']:.1f} mN, "
            f"{time.monotonic() - start:.0f} s",
            flush=True,
        )
        return scores

    return evaluate


def main(argv: Sequence[str] | None = None) -> None:
    """Runs one offline campaign and draws its boundary.

    Args:
        argv: Command-line arguments; ``sys.argv`` when ``None``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "BEACON on the foil, offline: fill lift and drag with the "
            "foil_force law, then draw the boundary."
        )
    )
    for setting in _SETTINGS:
        parser.add_argument(
            f"--{setting.replace('_', '-')}",
            type=int,
            default=None,
            help=f"BEACON's {setting} (default: the campaign's).",
        )
    parser.add_argument(
        "--water-speed",
        type=float,
        default=optimum.WATER_SPEED_M_S,
        help="The water speed, m/s (default: %(default)s, at 300 RPM).",
    )
    parser.add_argument(
        "--wall-limit",
        type=float,
        default=campaign.WALL_LIMIT_MM,
        help="How far link 7's tip may reach, mm (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder (default: a timestamped one under results/).",
    )
    args = parser.parse_args(argv)

    out = args.out or _RESULTS / time.strftime("%Y-%m-%d_%H-%M-%S")
    overrides = {
        s: getattr(args, s) for s in _SETTINGS if getattr(args, s) is not None
    }
    config = campaign.beacon_config(out, **overrides)
    solver = BeaconSolver(
        config, admissible=campaign.trailing_edge_clear(args.wall_limit)
    )
    evaluator = _reporting(
        campaign.offline_evaluator(args.water_speed), config.budget
    )
    result = solver.run(evaluator)
    write_boundary_report(
        trials=result.trials,
        outputs=list(campaign.OUTPUTS),
        out_dir=out,
        start_size=config.init_size,
    )

    points = np.array(
        [
            [t.scores["lift_mn"], t.scores["drag_mn"]]
            for t in result.trials
            if np.isfinite(
                [t.scores.get(o, np.nan) for o in campaign.OUTPUTS]
            ).all()
        ]
    )
    boundary = find_boundary(points)
    print(
        f"[beacon] {len(result.trials)} poses; boundary of "
        f"{len(boundary.indices)} at alpha {boundary.alpha:.3f}, area "
        f"{polygon_area(points[boundary.indices]):.1f} mN^2, "
        f"{'trusted' if boundary.trusted else 'NOT trusted'}; files in {out}"
    )


if __name__ == "__main__":
    main()

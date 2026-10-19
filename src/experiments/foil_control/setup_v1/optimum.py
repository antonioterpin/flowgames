"""The foil's best pose for lift over drag, found offline.

NeuralFoil has no dynamics, so at a fixed water speed the foil's lift over
drag depends on its pose alone, and the best pose can be searched for
directly: the known answer the first foil experiment checks its agent
against. Each pose is scored as in a run: the simulated KSTX06plus's push
for it, through the channel's ``foil_force`` law, as lift over drag with
drag floored at 1 mN, as the reward computes it.

The search is SciPy's differential evolution over the 7 joint angles,
each within ±5 deg, run for its whole budget of generations, then
polished. It takes about 50 s with NeuralFoil (the ``sim-foil`` extra):

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.optimum \
        [--water-speed 0.21312] [--seed 0]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution

from flowgames.actuation.hw.kstx06plus.config import JOINT_ANGLE_LIMIT_DEG
from flowgames.actuation.sim.kstx06plus.actuator import shape_payload
from flowgames.actuation.sim.kstx06plus.foil import N_JOINTS
from flowgames.sim_water_channel.foil_force import shape_forces

JOINT_LIMIT_DEG = JOINT_ANGLE_LIMIT_DEG
# The physical setup's water at 300 RPM, as the hydrofoil repository
# calibrates it.
WATER_SPEED_M_S = 0.21312
DRAG_FLOOR_MN = 1.0
MAXITER = 150  # generations; seeds 0 and 1 agree on the best pose by then


@dataclass(frozen=True)
class FoilPose:
    """A pose and its forces.

    Attributes:
        joint_angles_deg: The 7 joint angles, FlowGames' geometric degrees.
        lift_mn: Lift, mN.
        drag_mn: Drag, mN.
        confidence: The model's confidence in these forces, 0 to 1.
    """

    joint_angles_deg: tuple[float, ...]
    lift_mn: float
    drag_mn: float
    confidence: float

    @property
    def lift_to_drag(self) -> float:
        """Lift over drag, drag floored at 1 mN."""
        return lift_to_drag(self.lift_mn, self.drag_mn)


def lift_to_drag(lift_mn: float, drag_mn: float) -> float:
    """Lift over drag, as the reward computes it: drag at least 1 mN."""
    return lift_mn / max(drag_mn, DRAG_FLOOR_MN)


def law_settings(water_speed_m_s: float) -> dict[str, Any]:
    """The ``foil_force`` law's settings: NeuralFoil at this water speed."""
    return {
        "actuator_key": "foil",
        "water_speed_m_s": water_speed_m_s,
        "aero_model": "neuralfoil",
    }


def evaluate(
    sim_params: dict[str, Any], joint_angles_deg: Sequence[float] | np.ndarray
) -> FoilPose:
    """One pose's forces, as a run's channel computes them.

    Args:
        sim_params: The ``foil_force`` law's settings.
        joint_angles_deg: The 7 joint angles, FlowGames' geometric degrees.

    Returns:
        The pose, with its lift, drag and the model's confidence.

    Raises:
        ValueError: If a setting is wrong, or the angles are not 7 finite
            numbers.
        ImportError: If the model's package is not installed.
    """
    angles = tuple(float(angle) for angle in joint_angles_deg)
    forces = shape_forces(sim_params, shape_payload(angles))
    return FoilPose(
        joint_angles_deg=angles,
        lift_mn=forces.lift_mn,
        drag_mn=forces.drag_mn,
        confidence=forces.confidence,
    )


def search(
    score: Callable[[np.ndarray], float],
    *,
    seed: int = 0,
    maxiter: int = MAXITER,
) -> np.ndarray:
    """The pose with the highest score, every joint within ±5 deg.

    Args:
        score: A pose's score, higher is better.
        seed: The search's random seed; the same seed, the same pose.
        maxiter: How many generations the search runs.

    Returns:
        The best pose's 7 joint angles, degrees.
    """
    result = differential_evolution(
        lambda angles: -score(angles),
        [(-JOINT_LIMIT_DEG, JOINT_LIMIT_DEG)] * N_JOINTS,
        rng=seed,
        maxiter=maxiter,
        tol=0.0,  # never stop early: a margin, at twice the default's time
        polish=True,
    )
    return np.clip(result.x, -JOINT_LIMIT_DEG, JOINT_LIMIT_DEG)


def best_lift_to_drag(
    sim_params: dict[str, Any], *, seed: int = 0, maxiter: int = MAXITER
) -> FoilPose:
    """The pose with the best lift over drag.

    Args:
        sim_params: The ``foil_force`` law's settings.
        seed: The search's random seed.
        maxiter: How many generations the search runs.

    Returns:
        The best pose, with its forces.
    """
    best = search(
        lambda angles: evaluate(sim_params, angles).lift_to_drag,
        seed=seed,
        maxiter=maxiter,
    )
    return evaluate(sim_params, best)


def describe(pose: FoilPose, *, water_speed_m_s: float, seed: int) -> str:
    """The best pose and its forces, for the console."""
    angles = " ".join(f"{angle:+.2f}" for angle in pose.joint_angles_deg)
    return "\n".join(
        [
            f"The best lift over drag at {water_speed_m_s} m/s "
            f"(NeuralFoil, seed {seed}):",
            f"  joint angles, deg: {angles}",
            f"  lift {pose.lift_mn:.1f} mN, drag {pose.drag_mn:.1f} mN: "
            f"L/D {pose.lift_to_drag:.2f}",
            f"  NeuralFoil's confidence {pose.confidence:.2f}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Search for the best pose and print it."""
    parser = argparse.ArgumentParser(
        description="The foil's best pose for lift over drag, offline."
    )
    parser.add_argument(
        "--water-speed",
        type=float,
        default=WATER_SPEED_M_S,
        help=(
            "The water speed, m/s (default: %(default)s, the physical "
            "setup's)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="The search's random seed (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    pose = best_lift_to_drag(law_settings(args.water_speed), seed=args.seed)
    print(describe(pose, water_speed_m_s=args.water_speed, seed=args.seed))


if __name__ == "__main__":
    main()

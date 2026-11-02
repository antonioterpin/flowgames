"""Find a reference foil pose using the steady simulated force law.

Differential evolution maximizes lift-to-drag subject to joint bounds,
optional tip clearance and a model-confidence threshold. NeuralFoil is
provided by the ``sim-foil`` extra. Use ``--help`` for search settings.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import NonlinearConstraint, differential_evolution

from experiments.shared.composition import load_shared_config
from flowgames.actuation.hw.kstx06plus.config import (
    JOINT_ANGLE_DEFAULT_DEG,
    JOINT_ANGLE_LIMIT_DEG,
)
from flowgames.actuation.sim.kstx06plus.actuator import shape_payload
from flowgames.actuation.sim.kstx06plus.foil import N_JOINTS, link_tip_mm
from flowgames.sim_water_channel.foil_force import shape_forces

# The search keeps to the joints' default travel, unless given a box.
JOINT_LIMIT_DEG = JOINT_ANGLE_DEFAULT_DEG
# The water speed at 300 RPM, as calibrated.
WATER_SPEED_M_S = 0.21312
DRAG_FLOOR_MN = 1.0
# The least confidence a searched pose may have: below it, NeuralFoil's
# forces are not trusted.
CONFIDENCE_FLOOR = 0.9
MAXITER = 150  # generations; seeds 0 and 1 agree on the best pose by then


@dataclass(frozen=True)
class FoilPose:
    """A pose and its forces.

    Attributes:
        joint_angles_deg: The 7 joint angles, geometric degrees.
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
        joint_angles_deg: The 7 joint angles, geometric degrees.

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
    joint_limit_deg: float = JOINT_LIMIT_DEG,
    wall_limit_mm: float | None = None,
    confidence: Callable[[np.ndarray], float] | None = None,
    confidence_floor: float = CONFIDENCE_FLOOR,
) -> np.ndarray:
    """The pose with the highest score, within the box and the wall.

    Args:
        score: A pose's score, higher is better.
        seed: The search's random seed; the same seed, the same pose.
        maxiter: How many generations the search runs.
        joint_limit_deg: How far each joint may turn either way, deg; at
            most the actuator ceiling.
        wall_limit_mm: How far link 7's tip may reach either side of the
            centreline, mm; ``None``, no wall.
        confidence: A pose's confidence, 0 to 1; ``None``, every pose is
            trusted.
        confidence_floor: The least confidence a pose may have.

    Returns:
        The best pose's 7 joint angles, degrees.

    Raises:
        ValueError: If the box is not above 0 and at most the ceiling.
    """
    if not 0.0 < joint_limit_deg <= JOINT_ANGLE_LIMIT_DEG:
        raise ValueError(
            f"joint_limit_deg must be above 0 and at most the joints' "
            f"{JOINT_ANGLE_LIMIT_DEG:g} deg, got {joint_limit_deg!r}."
        )
    constraints: list[NonlinearConstraint] = []
    if wall_limit_mm is not None:
        constraints.append(
            NonlinearConstraint(
                lambda angles: link_tip_mm(angles)[1],
                -wall_limit_mm,
                wall_limit_mm,
            )
        )
    if confidence is not None:
        constraints.append(
            NonlinearConstraint(confidence, confidence_floor, np.inf)
        )
    result = differential_evolution(
        lambda angles: -score(angles),
        [(-joint_limit_deg, joint_limit_deg)] * N_JOINTS,
        constraints=constraints,
        rng=seed,
        maxiter=maxiter,
        tol=0.0,  # never stop early: a margin, at twice the default's time
        polish=True,
    )
    return np.clip(result.x, -joint_limit_deg, joint_limit_deg)


def best_lift_to_drag(
    sim_params: dict[str, Any],
    *,
    seed: int = 0,
    maxiter: int = MAXITER,
    joint_limit_deg: float = JOINT_LIMIT_DEG,
    wall_limit_mm: float | None = None,
    confidence_floor: float | None = None,
) -> FoilPose:
    """The pose with the best lift over drag.

    Args:
        sim_params: The ``foil_force`` law's settings.
        seed: The search's random seed.
        maxiter: How many generations the search runs.
        joint_limit_deg: How far each joint may turn either way, deg.
        wall_limit_mm: How far link 7's tip may reach either side of the
            centreline, mm; ``None``, no wall.
        confidence_floor: The least confidence of the model's a pose may
            have; ``None``, every pose is trusted.

    Returns:
        The best pose, with its forces.
    """
    best = search(
        lambda angles: evaluate(sim_params, angles).lift_to_drag,
        seed=seed,
        maxiter=maxiter,
        joint_limit_deg=joint_limit_deg,
        wall_limit_mm=wall_limit_mm,
        confidence=(
            None
            if confidence_floor is None
            else lambda angles: evaluate(sim_params, angles).confidence
        ),
        confidence_floor=(
            CONFIDENCE_FLOOR if confidence_floor is None else confidence_floor
        ),
    )
    return evaluate(sim_params, best)


def describe(
    pose: FoilPose,
    *,
    water_speed_m_s: float,
    seed: int,
    joint_limit_deg: float = JOINT_LIMIT_DEG,
    wall_limit_mm: float | None = None,
    confidence_floor: float | None = None,
) -> str:
    """Format the selected pose, constraints and predicted forces."""
    angles = " ".join(f"{angle:+.2f}" for angle in pose.joint_angles_deg)
    wall = "no wall" if wall_limit_mm is None else f"{wall_limit_mm:g} mm wall"
    floor = (
        "any confidence"
        if confidence_floor is None
        else f"confidence at least {confidence_floor:g}"
    )
    tip = float(link_tip_mm(pose.joint_angles_deg)[1])
    return "\n".join(
        [
            f"The best lift over drag at {water_speed_m_s} m/s "
            f"(NeuralFoil, seed {seed}), joints within "
            f"±{joint_limit_deg:g} deg, {wall}, {floor}:",
            f"  joint angles, deg: {angles}",
            f"  link 7's tip {tip:.1f} mm",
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
            "The water speed, m/s (default: %(default)s, the speed at "
            "300 RPM)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="The search's random seed (default: %(default)s).",
    )
    parser.add_argument(
        "--joint-limit",
        type=float,
        default=JOINT_LIMIT_DEG,
        help=(
            "How far each joint may turn either way, deg (default: "
            f"%(default)s; at most {JOINT_ANGLE_LIMIT_DEG:g})."
        ),
    )
    parser.add_argument(
        "--wall-limit",
        type=float,
        default=load_shared_config("kstx06plus")["wall_limit_mm"],
        help=(
            "How far link 7's tip may reach either side of the centreline, "
            "mm (default: %(default)s, the setup's)."
        ),
    )
    parser.add_argument(
        "--confidence-floor",
        type=float,
        default=CONFIDENCE_FLOOR,
        help=(
            "The least confidence of NeuralFoil's a pose may have "
            "(default: %(default)s)."
        ),
    )
    args = parser.parse_args(argv)
    pose = best_lift_to_drag(
        law_settings(args.water_speed),
        seed=args.seed,
        joint_limit_deg=args.joint_limit,
        wall_limit_mm=args.wall_limit,
        confidence_floor=args.confidence_floor,
    )
    print(
        describe(
            pose,
            water_speed_m_s=args.water_speed,
            seed=args.seed,
            joint_limit_deg=args.joint_limit,
            wall_limit_mm=args.wall_limit,
            confidence_floor=args.confidence_floor,
        )
    )


if __name__ == "__main__":
    main()

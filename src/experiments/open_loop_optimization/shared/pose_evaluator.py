"""Hold normalized poses during force-measurement episodes."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from experiments.open_loop_optimization.shared.episode import (
    EpisodeEvaluator,
    EpisodeSample,
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.solvers.base import Params
from experiments.shared.force_metrics import force_statistics
from flowgames.environment.types import FlowGamesCmd


def force_pose_evaluator(
    env: Any,
    *,
    action_topic: str,
    actuator_node: str,
    action_from_params: Callable[[Params], np.ndarray],
    read_forces: Callable[[dict[str, Any]], tuple[float, float] | None],
    min_drag: float,
) -> EpisodeEvaluator:
    """Reach and settle at a candidate before collecting its finite forces."""

    def policy(params: Params) -> dict[str, Any]:
        return {action_topic: action_from_params(params).astype(np.float32)}

    def summarize(samples: Sequence[EpisodeSample]) -> dict[str, float]:
        forces = [
            pair
            for sample in samples
            if (pair := read_forces(sample.observation)) is not None
        ]
        scores = force_statistics(np.asarray(forces), min_drag=min_drag)
        if not scores["n_readings"]:
            raise IncompleteEpisodeError("The episode produced no valid forces")
        return scores

    return EpisodeEvaluator(
        env,
        policy=policy,
        summarize=summarize,
        reset_steps=lambda params: [
            [
                (
                    actuator_node,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "position",
                            "values": policy(params)[action_topic],
                            "wait": True,
                        },
                    ),
                )
            ]
        ],
    )

"""Build the foil experiment's reset stages and episode configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.shared.data_collection import reference_metrics
from experiments.shared.motor_layout import MotorLayout
from flowgames.actuation.kstx06plus.config import FOIL_JOINT_NODES
from flowgames.environment.types import FlowGamesCmd
from flowgames.environment.utils import validate_reset_command


def _reference_command(reference: Mapping[str, Any]) -> FlowGamesCmd:
    """Validate a topic reference and build its reset collection command."""
    if set(reference) != {"topic", "duration"}:
        raise ValueError("reference requires a topic and duration in seconds")
    topic = reference["topic"]
    if not isinstance(topic, str) or not topic:
        raise ValueError("reference.topic must be a nonempty string")
    command = FlowGamesCmd(
        command="data_collection",
        data={
            "topic": topic,
            "duration": reference["duration"],
            "fn": partial(reference_metrics, output_key=f"{topic}_reference"),
        },
    )
    validate_reset_command(command, local=True)
    return command


def _pose_stage(values: list[float]) -> list[tuple[str, FlowGamesCmd]]:
    """Reach a normalized foil pose before continuing the reset."""
    return [
        (
            Nodes.FOIL,
            FlowGamesCmd(
                command="set_actuators",
                data={
                    "actuation_mode": "position",
                    "values": values,
                    "wait": True,
                },
            ),
        )
    ]


def _pose_stages(
    reset_foil_targets: Sequence[float] | None,
    reset_agent: str | None,
    reset_home: bool,
) -> list:
    """The reset stages that bring the foil to its episode pose.

    A fixed home pose (all zeros) after the neutral stage needs no stage of
    its own: the neutral stage has already reached and settled there.
    """
    if reset_agent is not None and reset_foil_targets is not None:
        raise ValueError("Choose a fixed reset pose or an agent-supplied pose")
    if reset_agent is not None:
        return [{"from_agent": reset_agent}]
    if reset_foil_targets is None:
        return []
    targets = list(reset_foil_targets)
    if len(targets) != len(FOIL_JOINT_NODES) or any(
        not np.isfinite(value) or abs(value) > 1 for value in targets
    ):
        raise ValueError("reset_foil_targets needs one action per joint")
    if reset_home and all(value == 0 for value in targets):
        return []
    return [_pose_stage(targets)]


def build_env_config(
    *,
    training_run_name: str,
    max_episodes: int,
    max_steps_per_episode: int,
    reset_settle_s: float,
    experiment_name: str,
    propellers: MotorLayout,
    home_settle_s: float | None = None,
    reset_foil_targets: Sequence[float] | None = None,
    reset_agent: str | None = None,
    reset_home: bool = True,
    network_camera: bool = False,
    reference: Mapping[str, Any] | None = None,
    observe_flow: bool = False,
    force_mean: bool = False,
    force_mean_warmup_readings: int = 0,
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for foil_control.

    Args:
        training_run_name: Name identifying this training run.
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        reset_settle_s: Wait at the pose the episode starts from, and at
            every other reset pose unless ``home_settle_s`` is set.
        experiment_name: Name of the experiment.
        propellers: Propeller layout and reset speeds. Every reset waits
            until each propeller reports its speed.
        home_settle_s: Wait at home when the reset then moves to another
            pose; None waits ``reset_settle_s``. An episode that starts at
            home waits ``reset_settle_s`` there.
        reset_foil_targets: Normalized pose to reach before the episode. A
            home pose (all zeros) after the neutral stage adds no second
            settle.
        reset_agent: Agent supplying command steps at each reset.
        reset_home: Send zero joint commands before the next episode.
        network_camera: Include episode recording in lifecycle commands.
        reference: Topic and duration in seconds for a zero-command baseline;
            None skips collection. The mean is stored as <topic>_reference.
        observe_flow: Include the vision node in episode lifecycle commands.
        force_mean: Reset cumulative force estimates after settling.
        force_mean_warmup_readings: Fresh readings required before starting.

    Returns:
        The env config dict with ``reset_spec``, command topics, and run
        metadata for :class:`FlowGamesEnvironment`.
    """
    if not np.isfinite(reset_settle_s) or reset_settle_s < 0:
        raise ValueError("reset_settle_s must be finite and nonnegative")
    if home_settle_s is not None and (
        not np.isfinite(home_settle_s) or home_settle_s < 0
    ):
        raise ValueError("home_settle_s must be finite and nonnegative")
    pose_stages = _pose_stages(reset_foil_targets, reset_agent, reset_home)
    reference_command = (
        _reference_command(reference) if reference is not None else None
    )
    # Wait for both propellers to report their speeds. A propeller that
    # misses its command is commanded again; one that never starts ends the
    # run instead of settling on half the flow.
    flow = (
        Nodes.PROPELLERS,
        FlowGamesCmd(
            command="set_actuators",
            data={
                "actuation_mode": "speed",
                "values": list(propellers.reset_baseline),
                "wait": True,
            },
        ),
    )
    initial_stage = (
        _pose_stage([0.0] * len(FOIL_JOINT_NODES)) if reset_home else []
    )
    initial_stage.append(flow)
    reset_spec: list = []
    if reset_home or not pose_stages:
        pose_stages.insert(0, initial_stage)
    else:
        reset_spec.append(initial_stage)
    # The stop at home before another pose may take its own wait; the pose
    # the episode starts from always waits reset_settle_s.
    settles = [reset_settle_s] * len(pose_stages)
    if reset_home and len(pose_stages) > 1 and home_settle_s is not None:
        settles[0] = home_settle_s
    for index, (stage, settle_s) in enumerate(
        zip(pose_stages, settles, strict=True)
    ):
        reset_spec.extend(
            [
                stage,
                [
                    (
                        Nodes.ENV,
                        FlowGamesCmd(
                            command="sleep", data={"duration": settle_s}
                        ),
                    )
                ],
            ]
        )
        if index == 0 and reset_home and reference_command is not None:
            reset_spec.append([(Nodes.ENV, reference_command)])
    command_topics = {
        Nodes.FOIL: Topics.FOIL_CMD,
        Nodes.LOADCELL: Topics.LOADCELL_CMD,
        Nodes.PROPELLERS: Topics.PROPELLERS_CMD,
    }
    if network_camera:
        command_topics[Nodes.NETWORK_CAMERA] = Topics.NETWORK_CAMERA_CMD
    if observe_flow:
        command_topics[Nodes.VISION] = Topics.VISION_CMD
    if force_mean:
        command_topics[Nodes.FORCE_MEAN] = Topics.FORCE_MEAN_CMD
        reset_spec.append(
            [
                (
                    Nodes.FORCE_MEAN,
                    FlowGamesCmd(
                        command="reset_filter_bank",
                        data={"warmup_samples": force_mean_warmup_readings},
                    ),
                )
            ]
        )
    return {
        "env_node_name": Nodes.ENV,
        "command_topics": command_topics,
        "reset_spec": reset_spec,
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }

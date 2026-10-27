r"""Environment / motor configuration factory for drag_control (setup_v1).

Builds the env config (reset_spec, command_topics, metadata) for the
motor layout (:mod:`experiments.shared.motor_layout`: CAN ids, per-motor
max actuation speeds, normalised propeller baselines) of an arbitrary
number of cylinders + propellers.

Propellers and cylinders are homogeneous MyActuator CAN motors; their
role is defined by configuration:

- **Propellers** hold at a constant signed RPM. They are set once, from
  their reset baseline, and are *never* commanded by the agent during an
  episode -- otherwise a fresh policy could drag the propellers toward
  0 RPM (destroying the flow being studied) and reward-hack
  ``drag_reduction`` by slowing propellers instead of actuating the
  cylinders.
- **Cylinders** are the only motors commanded by the RL agent (PPO /
  Dreamer); the agent's action dimension equals ``n_cylinders``.

Motor ordering is **cylinders-then-propellers**. The unified MyActuator
node applies the agent's ``MOTOR_ACTION`` positionally (action index
``i`` -> ``motor_ids[i]``), so putting the cylinders first lets the
agent's width-``n_cylinders`` action address exactly the cylinders,
while the trailing propeller channels are left at their reset baseline
(the actuator leaves motors it is not commanded unchanged). This is the
single-node analogue of setup_v0, where the agent commands only the
separate cylinder node and the propeller node is baseline-only.

The agent outputs normalised commands in :math:`[-1, 1]`; the actual RPM
is obtained by multiplying by each motor's ``max_actuation_speed``.  For
a propeller commanded at signed speed :math:`s` RPM during reset, we set
``max_actuation_speed = |s|`` and the reset baseline to
:math:`\operatorname{sign}(s)`, so

.. math::

    \text{baseline} \cdot \text{max\_actuation\_speed} = s \text{ RPM}.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.shared.data_collection import collect_torque_reference
from experiments.shared.motor_layout import MotorLayout
from experiments.shared.viewer import motor_layout_panels
from flowgames.environment.types import FlowGamesCmd

TORQUE_REFERENCE_KEY: str = "torque_reference"

_VIEWER_CFG: Path = Path(__file__).resolve().parent / "configs" / "viewer.yaml"


def build_env_config(
    *,
    training_run_name: str,
    layout: MotorLayout,
    max_episodes: int,
    max_steps_per_episode: int,
    reset_settle_s: float,
    experiment_name: str,
    reset_sim: bool,
    vision_required: bool = True,
    torque_reference: bool = True,
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for drag_control.

    Args:
        training_run_name: Name identifying this training run.
        layout: Resolved motor layout (sets the reset action dim).
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        reset_settle_s: Seconds the reset waits for the flow to settle
            before the torque reference is collected.
        experiment_name: Name of the experiment.
        reset_sim: Whether a simulated water channel is live for the
            run; adds the reset stage that clears its state between
            episodes.
        vision_required: Whether vision participates in lifecycle commands.
        torque_reference: Whether the torque node runs and the reset ends
            by collecting the torque reference; without it the reset only
            sets the motors and waits.

    Returns:
        The env config dict with ``reset_spec``, command topics, and run
        metadata for :class:`FlowGamesEnvironment`.
    """
    reset_zeros: list[float] = [0.0] * layout.n_total
    reset_baseline: list[float] = list[float](layout.reset_baseline)

    # Unlike the open-loop sweeps, the torque reference is collected on
    # both backends: the reward is reference-relative, so a sim run
    # without the reference would raise on its first reward.
    reset_spec: list[list[tuple[str, FlowGamesCmd]]] = []
    collection: list[list[tuple[str, FlowGamesCmd]]] = []
    if torque_reference:
        collection.append(
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="data_collection",
                        data={
                            "topic": Topics.TORQUE_FILTERED,
                            "fn": functools.partial(
                                collect_torque_reference,
                                torque_topic=Topics.TORQUE_FILTERED,
                                output_key=TORQUE_REFERENCE_KEY,
                                window_size=30,
                                stable_after=3.0,
                                stability_range=(-0.15, 0.15),
                            ),
                        },
                    ),
                ),
            ]
        )
    # The simulated channel is hosted behind the torque node.
    if reset_sim and torque_reference:
        reset_spec.append(
            [
                (
                    Nodes.TORQUE,
                    FlowGamesCmd(command="reset_simulation", data={}),
                ),
            ]
        )
    return {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.MOTORS: Topics.MOTORS_CMD,
            **({Nodes.VISION: Topics.VISION_CMD} if vision_required else {}),
            **({Nodes.TORQUE: Topics.TORQUE_CMD} if torque_reference else {}),
            Nodes.FILTER: Topics.FILTER_CMD,
        },
        "reset_spec": [
            *reset_spec,
            [
                (
                    Nodes.MOTORS,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "values": reset_zeros,
                            "wait": False,
                        },
                    ),
                ),
            ],
            [
                (
                    Nodes.MOTORS,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "values": reset_baseline,
                            "wait": False,
                        },
                    ),
                ),
            ],
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="sleep",
                        data={"duration": reset_settle_s},
                    ),
                ),
            ],
            *collection,
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }


def fill_simulation_defaults(
    config: dict[str, Any], *, prop_speeds_rpm: list[float]
) -> dict[str, Any]:
    """Derive the wake law's neutral from the propeller reset level.

    Follows the open-loop presets' convention: ``freq_shift_neutral``
    equals the props' reset level -- the law's ``p``, the *signed* mean
    propeller speed over ``prop_rpm_ref`` -- so the resonance band sits
    unshifted at baseline and only a commanded deviation moves it. A
    ``null`` neutral in the config selects this derivation; a number
    pins it. With no propellers the neutral is irrelevant to the law
    and set to ``1.0``.

    Args:
        config: The resolved run config; its ``simulation.sim_params``
            section is filled in place.
        prop_speeds_rpm: Signed reset RPM of each propeller.

    Returns:
        The same config, with a numeric ``freq_shift_neutral``.
    """
    simulation = config.get("simulation")
    if not isinstance(simulation, dict):
        return config
    params: dict[str, Any] = simulation.setdefault("sim_params", {})
    if params.get("freq_shift_neutral") is None:
        prop_rpm_ref = float(params.get("prop_rpm_ref", 800.0))
        speeds = [float(speed) for speed in prop_speeds_rpm]
        params["freq_shift_neutral"] = (
            sum(speeds) / len(speeds) / prop_rpm_ref if speeds else 1.0
        )
    return config


def build_viewer_config(
    layout: MotorLayout,
    *,
    torque: bool = True,
    flow: bool = False,
    extra_panels: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Viewer config for a v1 run: torque, flow and one panel per motor.

    The static parts (ports, rates) come from ``configs/viewer.yaml``; the
    motor panels follow the resolved layout.
    The agent's width-``n_cylinders`` action is applied positionally, so
    a cylinder command is always attributable: cylinder panels overlay
    the commanded speed on the measured one, both on an RPM axis (see
    :func:`overlay_scales`). The trailing propeller channels are never
    commanded during an episode -- the reset baseline holds them -- so
    their panels plot the measured speed alone, which makes a propeller
    drifting off its baseline directly visible.

    Args:
        layout: Resolved motor layout whose motors each get a panel.
        torque: Whether the torque node runs, adding its filtered torque.
        flow: Whether the vision node publishes the flow, adding its image.
        extra_panels: Panels placed before the motor panels.

    Returns:
        The viewer config dict, ready to serve.
    """
    config = dict(gg.load_configuration(str(_VIEWER_CFG)))
    if flow:
        config["streams"] = [
            *(config.get("streams") or []),
            {
                "name": "Flow",
                "topic": Topics.VISION_FLOW,
                "kind": "flow",
                "node": Nodes.VISION,
                "transform": "flow_viz",
            },
        ]
    panels: list[dict[str, Any]] = list(config.get("panels") or [])
    if torque:
        panels.append(
            {
                "name": "Torque",
                "unit": "N·m",
                "series": [
                    {
                        "label": "filtered",
                        "topic": Topics.TORQUE_FILTERED,
                        "kind": "scalar",
                        "node": Nodes.TORQUE,
                    }
                ],
            }
        )
    panels += extra_panels
    panels += motor_layout_panels(
        layout,
        action_topic=Topics.MOTOR_ACTION,
        speed_topic=Topics.MOTOR_SPEED,
        env_node=Nodes.ENV,
        motors_node=Nodes.MOTORS,
    )
    config["panels"] = panels
    return config

r"""Environment / motor configuration factory for drag_control (setup_v1).

Builds the env config (reset_spec, command_topics, metadata) and the
motor layout (CAN ids, per-motor max actuation speeds, normalised
propeller baselines) for an arbitrary number of cylinders + propellers.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.shared.data_collection import collect_torque_reference
from flowgames.actuation.units import overlay_scales
from flowgames.environment.types import FlowGamesCmd

TORQUE_REFERENCE_KEY: str = "torque_reference"

_EPS_RPM: float = 1.0

_VIEWER_CFG: Path = Path(__file__).resolve().parent / "configs" / "viewer.yaml"


@dataclass(frozen=True)
class MotorLayout:
    """Resolved motor layout for a drag_control run.

    Motors are ordered **cylinders-then-propellers** so the agent's
    width-``n_cylinders`` action (applied positionally by the motor node)
    addresses exactly the cylinders; the trailing propeller channels stay
    at their reset baseline.

    Attributes:
        motor_ids: CAN ids in the order cylinders-then-propellers.
        max_actuation_speed: Per-motor max RPM, same order as ``motor_ids``.
        reset_baseline: Per-motor normalised reset value in [-1, 1], same
            order as ``motor_ids`` (cylinders 0.0, then propeller biases).
        n_props: Number of propellers.
        n_cylinders: Number of cylinders (= the agent action dimension).
    """

    motor_ids: list[int]
    max_actuation_speed: list[float]
    reset_baseline: list[float]
    n_props: int
    n_cylinders: int

    @property
    def n_total(self) -> int:
        """Total motor count (= ``n_props + n_cylinders``).

        Returns:
            The sum of ``n_props`` and ``n_cylinders``.
        """
        return self.n_props + self.n_cylinders


def _prop_signal(speed_rpm: float) -> tuple[float, float]:
    """Return ``(max_rpm, normalised_bias)`` for a propeller speed.

    Args:
        speed_rpm: Signed propeller speed in RPM.

    Returns:
        Tuple of ``(max_rpm, normalised_bias)``: the magnitude used as the
        motor's max actuation speed and the signed reset baseline in
        ``[-1, 1]``.
    """
    if speed_rpm > 0:
        return speed_rpm, 1.0
    if speed_rpm < 0:
        return -speed_rpm, -1.0
    return _EPS_RPM, 0.0


def build_motor_layout(
    *,
    prop_ids: list[int],
    prop_speeds_rpm: list[float],
    cylinder_ids: list[int],
    cylinder_max_rpm: float,
) -> MotorLayout:
    """Resolve the propeller + cylinder layout.

    Args:
        prop_ids: CAN ids of the propellers.
        prop_speeds_rpm: Signed RPM speeds, one per propeller.
        cylinder_ids: CAN ids of the cylinders.
        cylinder_max_rpm: Max cylinder RPM; the agent's [-1, 1] action
            scales to it.

    Returns:
        The resolved :class:`MotorLayout` with motors ordered
        cylinders-then-propellers (so the agent's width-``n_cylinders``
        action addresses exactly the cylinders).

    Raises:
        ValueError: If ``prop_ids`` and ``prop_speeds_rpm`` differ in length.
    """
    if len(prop_ids) != len(prop_speeds_rpm):
        raise ValueError(
            f"prop_ids length ({len(prop_ids)}) != "
            f"prop_speeds_rpm length ({len(prop_speeds_rpm)})"
        )

    n_props: int = len(prop_ids)
    n_cylinders: int = len(cylinder_ids)

    prop_signals: list[tuple[float, float]] = [
        _prop_signal(speed_rpm=float(s)) for s in prop_speeds_rpm
    ]
    prop_max: list[float] = [m for m, _ in prop_signals]
    prop_bias: list[float] = [b for _, b in prop_signals]

    # Cylinders first: the agent's width-n_cylinders action is applied
    # positionally by the motor node (action index i -> motor_ids[i]), so
    # cylinders must occupy indices 0..n_cylinders-1. Propellers follow and
    # are only ever set from their reset baseline (never by the agent).
    return MotorLayout(
        motor_ids=list[int](cylinder_ids) + list[int](prop_ids),
        max_actuation_speed=[cylinder_max_rpm] * n_cylinders + prop_max,
        reset_baseline=[0.0] * n_cylinders + prop_bias,
        n_props=n_props,
        n_cylinders=n_cylinders,
    )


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
    torque_required: bool = True,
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
        torque_required: Disable torque calibration and reference collection
            for flow-only objectives.

    Returns:
        The env config dict with ``reset_spec``, command topics, and run
        metadata for :class:`FlowGamesEnvironment`.
    """
    reset_baseline: list[float] = list[float](layout.reset_baseline)

    # Unlike the open-loop sweeps, the torque reference is collected on
    # both backends: the reward is reference-relative, so a sim run
    # without the reference would raise on its first reward.
    reset_spec: list[list[tuple[str, FlowGamesCmd]]] = []
    if reset_sim:
        reset_spec.append(
            [
                (
                    Nodes.TORQUE,
                    FlowGamesCmd(command="reset_simulation", data={}),
                ),
            ]
        )
    config = {
        "env_node_name": Nodes.ENV,
        # Hardware calibration belongs to the experiment lifecycle: stop all
        # motors, force one minute at rest, then zero before circulation.
        "startup_spec": [] if reset_sim else [
            [(Nodes.MOTORS, FlowGamesCmd(command="set_actuators", data={
                "actuation_mode": "speed", "values": [0.0] * layout.n_total,
                "wait": True,
            }))],
            [(Nodes.ENV, FlowGamesCmd(command="sleep", data={"duration": 60.0}))],
            [(Nodes.TORQUE, FlowGamesCmd(command="set_zero", data={}))],
        ],
        "command_topics": {
            Nodes.MOTORS: Topics.MOTORS_CMD,
            **({Nodes.VISION: Topics.VISION_CMD} if vision_required else {}),
            Nodes.TORQUE: Topics.TORQUE_CMD,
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
                            "values": reset_baseline,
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
                                # Ten seconds at the 30 Hz torque publisher.
                                window_size=300,
                                stable_after=0.0,
                                stability_range=(-0.15, 0.15),
                            ),
                        },
                    ),
                ),
            ],
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }
    if not torque_required:
        config["startup_spec"] = []
        config["command_topics"].pop(Nodes.TORQUE)
        config["reset_spec"] = [
            [(Nodes.MOTORS, FlowGamesCmd(
                command="set_actuators",
                data={"actuation_mode": "speed", "values": reset_baseline,
                      "wait": False},
            ))],
            [(Nodes.ENV, FlowGamesCmd(
                command="sleep", data={"duration": reset_settle_s},
            ))],
        ]
    return config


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


def build_viewer_config(layout: MotorLayout) -> dict[str, Any]:
    """Viewer config for a v1 run: torque plus one panel per motor.

    The static parts (ports, rates, the torque panel) come from
    ``configs/viewer.yaml``; the motor panels follow the resolved layout.
    The agent's width-``n_cylinders`` action is applied positionally, so
    a cylinder command is always attributable: cylinder panels overlay
    the commanded speed on the measured one, both on an RPM axis (see
    :func:`overlay_scales`). The trailing propeller channels are never
    commanded during an episode -- the reset baseline holds them -- so
    their panels plot the measured speed alone, which makes a propeller
    drifting off its baseline directly visible.

    Args:
        layout: Resolved motor layout whose motors each get a panel.

    Returns:
        The viewer config dict, ready to serve.
    """
    config = dict(gg.load_configuration(str(_VIEWER_CFG)))
    panels: list[dict[str, Any]] = list(config.get("panels", []))
    for position, motor_id in enumerate(layout.motor_ids):
        is_cylinder = position < layout.n_cylinders
        cmd_scale, fb_scale = overlay_scales(
            layout.max_actuation_speed[position]
        )
        series: list[dict[str, Any]] = []
        if is_cylinder:
            series.append(
                {
                    "label": "commanded",
                    "topic": Topics.MOTOR_ACTION,
                    "kind": "feedback",
                    "index": position,
                    "scale": cmd_scale,
                    "node": Nodes.ENV,
                }
            )
        series.append(
            {
                "label": "measured",
                "topic": Topics.MOTOR_SPEED,
                "kind": "feedback",
                "index": position,
                "scale": fb_scale,
                "node": Nodes.MOTORS,
            }
        )
        kind = "cylinder" if is_cylinder else "propeller"
        panels.append(
            {"name": f"{kind} {motor_id}", "unit": "rpm", "series": series}
        )
    config["panels"] = panels
    return config

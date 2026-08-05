"""Base configuration factory for open_loop_optimization (setup_v0).

A **team** in setup_v0's open-loop experiment is one sine agent running
against a fixed hardware node: either ``motor`` (Maxon cylinder) or
``prop`` (Apisqueen propellers). Teams are declared in the Hydra
``teams=`` group; each has its own reward and sine spec, so v0 supports
motor-only, prop-only, and motor+prop sweeps through one entry point.

Each team drives a single serial device: the Maxon cylinder motor on its
serial bus, or the Apisqueen propellers on their serial ESC.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.open_loop_optimization.common.reward_fns import (
    build_open_loop_reward_fns,
)
from experiments.open_loop_optimization.common.sine import SineSpec, parse_sine
from experiments.open_loop_optimization.common.viewer import rpm_scales
from experiments.open_loop_optimization.setup_v0.configs.agents import (
    team_agent_id,
)
from experiments.open_loop_optimization.setup_v0.configs.network import (
    Nodes,
    Topics,
)
from experiments.shared.agents import launch_sine_agent
from experiments.shared.data_collection import collect_torque_reference
from flowgames.actuation import launch_actuator
from flowgames.environment.types import FlowGamesCmd
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor

PROP_BASELINE: float = 0.23
# On hardware this lets the flow settle between trials; in sim there is no
# physical flow, so the wait is pure dead time (60 s/trial).
RESET_ENV_SLEEP_S: float = 60.0 if RUN_ON_HARDWARE else 0.0
TORQUE_REFERENCE_KEY: str = "torque_reference"
_SHARED_CFG_DIR: str = "src/experiments/shared/configs"
_VIEWER_CFG: Path = Path(__file__).resolve().parent / "configs" / "viewer.yaml"

_ALLOWED_TEAM_NAMES: frozenset[str] = frozenset({"motor", "prop"})
_N_PROPS: int = 3
_AGENT_RATE_HZ: float = 30.0

# Reset-baseline (collect_torque_reference) tuning. In sim the channel torque
# is clean and settles immediately, so a short, symmetric band is reliable and
# fast; on hardware the longer window and positive-only range match the noisy
# physical sensor.
_DC_WINDOW_SIZE: int = 30
_DC_STABLE_AFTER_S: float = 3.0 if RUN_ON_HARDWARE else 1.0
_DC_STABILITY_RANGE: tuple[float, float] = (
    (0.0, 0.095) if RUN_ON_HARDWARE else (-0.05, 0.05)
)
# Sim torque smoothing. The matched-filter law re-estimates the amplitude every
# push, and its 2 s wall-clock window drifts off an integer number of periods,
# so the raw estimate wobbles (~0.3 s leakage ripple). A ~1 s trailing average
# smooths that ripple into a clean signal without the hardware filter's ~33 s
# lag (a 1000-sample window at 30 Hz).
_SIM_TORQUE_AVG_WINDOW: int = 30


@dataclass(frozen=True)
class TeamSpec:
    """Resolved team definition for open_loop_optimization."""

    name: str  # "motor" or "prop"
    reward: str
    sine: SineSpec
    # Only meaningful for "motor"--overrides maxon.yaml's
    # ``max_actuation_speed`` (RPM) per trial.
    max_actuation_speed: float | None = None


def teams_from_config(teams_cfg: dict[str, dict[str, Any]]) -> list[TeamSpec]:
    """Resolve a teams config block into a list of :class:`TeamSpec`.

    Args:
        teams_cfg: Mapping of team name -> team dict with keys
            ``reward`` (str), ``sine`` (dict with amp/bias/freq_hz) and
            an optional ``max_actuation_speed`` (float, motor-only).

    Returns:
        A list of resolved :class:`TeamSpec` instances, one per entry in
        ``teams_cfg``.

    Raises:
        ValueError: On unknown team name, missing fields, or
            ``|amp| + |bias| > 1`` (violates the actuator normalisation
            constraint).
    """
    if not teams_cfg:
        raise ValueError("teams config is empty")

    teams: list[TeamSpec] = []
    for name, team_dict in teams_cfg.items():
        if name not in _ALLOWED_TEAM_NAMES:
            raise ValueError(
                f"team '{name}': must be one of {sorted(_ALLOWED_TEAM_NAMES)}"
            )

        reward = team_dict.get("reward")
        if not isinstance(reward, str) or not reward:
            raise ValueError(
                f"team '{name}': 'reward' must be a non-empty string"
            )

        sine = parse_sine(team_dict.get("sine") or {}, context=f"team '{name}'")

        max_speed = team_dict.get("max_actuation_speed")
        teams.append(
            TeamSpec(
                name=name,
                reward=reward,
                sine=sine,
                max_actuation_speed=(
                    float(max_speed) if max_speed is not None else None
                ),
            )
        )

    return teams


def build_viewer_config(teams: list[TeamSpec]) -> dict[str, Any]:
    """Viewer config for a v0 trial: torque, plus a panel per team.

    The static parts (ports, rates, the torque panel) come from
    ``configs/viewer.yaml``; the actuator panels are generated here, so a
    trial shows the teams it runs and nothing else. Each team drives its
    own node on its own action topic, so a command is always attributable:
    the motor panel overlays the commanded speed on the cylinder's measured
    one, both on an RPM axis (see :func:`rpm_scales`). The propellers plot
    their command alone -- the ESC reports RPM for a throttle command, so
    an overlay would put two different quantities on one axis, and it
    publishes no feedback for this experiment.

    Args:
        teams: Resolved teams; each contributes its panel.

    Returns:
        The viewer config dict, ready to serve.
    """
    config = dict(gg.load_configuration(str(_VIEWER_CFG)))
    panels: list[dict[str, Any]] = list(config.get("panels", []))

    motor_team = next((t for t in teams if t.name == "motor"), None)
    if motor_team is not None:
        max_rpm = float(_motor_config(motor_team)["max_actuation_speed"])
        cmd_scale, fb_scale = rpm_scales(max_rpm)
        panels.append(
            {
                "name": "Cylinder",
                "unit": "rpm",
                "series": [
                    {
                        "label": "commanded",
                        "topic": Topics.MOTOR_ACTION,
                        "kind": "feedback",
                        "index": 0,
                        "scale": cmd_scale,
                        "node": Nodes.ENV,
                    },
                    {
                        "label": "measured",
                        "topic": Topics.MOTOR_SPEED,
                        "kind": "feedback",
                        "index": 0,
                        "scale": fb_scale,
                        "node": Nodes.MOTOR,
                    },
                ],
            }
        )

    if any(t.name == "prop" for t in teams):
        panels.append(
            {
                "name": "Propellers",
                "unit": "throttle",
                "series": [
                    {
                        "label": f"prop {i}",
                        "topic": Topics.PROP_ACTION,
                        "kind": "feedback",
                        "index": i,
                        "node": Nodes.ENV,
                    }
                    for i in range(_N_PROPS)
                ],
            }
        )

    config["panels"] = panels
    return config


def _motor_config(motor_team: TeamSpec | None) -> dict[str, Any]:
    """Load maxon.yaml as a dict, optionally overriding the speed cap.

    Args:
        motor_team: Resolved motor team, or ``None`` when no motor team
            is present. When set and its ``max_actuation_speed`` is not
            ``None``, that value overrides ``max_actuation_speed`` (RPM)
            from ``maxon.yaml``.

    Returns:
        The ``maxon.yaml`` config as a dict, with ``max_actuation_speed``
        overridden when the motor team requests it.
    """
    cfg: dict[str, Any] = dict(
        gg.load_configuration(f"{_SHARED_CFG_DIR}/maxon.yaml")
    )
    if motor_team is not None and motor_team.max_actuation_speed is not None:
        cfg["max_actuation_speed"] = float(motor_team.max_actuation_speed)
    return cfg


def _torque_config() -> str | dict[str, Any]:
    """Torque-sensor config: the shared YAML on hardware, sim-clean in sim.

    The shared ``torque_sensor.yaml`` carries the GSV-3USB hardware noise
    chain -- a 1000-sample ``AverageFilter`` (~33 s of lag at 30 Hz) and a
    small additive disturbance sinusoid. In sim the water-channel law already
    produces an exact torque, so the long average only adds lag (it also stops
    the reset baseline from ever settling) and the disturbance only adds noise.
    In sim we keep the ``ScaleFilter`` sign flip, swap the 1000-sample average
    for a short (~1 s) one that smooths the matched filter's leakage wobble,
    and disable the disturbance.

    Returns:
        The shared YAML path on hardware, or a sim-clean config dict in sim.
    """
    if RUN_ON_HARDWARE:
        return f"{_SHARED_CFG_DIR}/torque_sensor.yaml"
    cfg: dict[str, Any] = dict(
        gg.load_configuration(f"{_SHARED_CFG_DIR}/torque_sensor.yaml")
    )
    # Keep the sign flip the law pre-compensates; swap the long hardware average
    # for a short one that smooths the matched-filter ripple without the lag.
    cfg["filter_configs"] = [
        {"type": "ScaleFilter", "parameters": {"scale": -1.0}},
        {
            "type": "AverageFilter",
            "parameters": {"window_size": _SIM_TORQUE_AVG_WINDOW},
        },
    ]
    # Silence the simulated-sensor disturbance so the baseline is exactly 0.
    cfg["sim_config"] = {"sin_amplitude": 0.0}
    return cfg


def build_base_configs(teams: list[TeamSpec]) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Build env/process/launcher/reward configs from a resolved team list.

    Args:
        teams: Resolved teams (``motor`` and/or ``prop``) that drive the
            process, env, and reward configs; at most one of each kind is
            used.

    Returns:
        process_configs, env_config, launcher_fns, reward_fns
    """
    motor_team = next((t for t in teams if t.name == "motor"), None)
    prop_team = next((t for t in teams if t.name == "prop"), None)

    process_configs: dict[str, dict[str, Any]] = {
        Nodes.PROP: {
            "type": "propellers",
            "launch_fn_name": "launch_actuator",
            "config": f"{_SHARED_CFG_DIR}/apisqueen.yaml",
        },
        Nodes.MOTOR: {
            "type": "cylinder_motor",
            "launch_fn_name": "launch_actuator",
            "config": _motor_config(motor_team),
        },
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": _torque_config(),
        },
    }

    if motor_team is not None:
        aid = team_agent_id(motor_team.name)
        process_configs[aid] = {
            "type": "agent",
            "launch_fn_name": "launch_sine_agent",
            "config": {
                "agent_id": aid,
                "action_topic": Topics.MOTOR_ACTION,
                "n_actuators": 1,
                "amp": motor_team.sine.amp,
                "bias": motor_team.sine.bias,
                "freq_hz": motor_team.sine.freq_hz,
                "rate_hz": _AGENT_RATE_HZ,  # steady push rate for sim channel
            },
        }

    if prop_team is not None:
        aid = team_agent_id(prop_team.name)
        process_configs[aid] = {
            "type": "agent",
            "launch_fn_name": "launch_sine_agent",
            "config": {
                "agent_id": aid,
                "action_topic": Topics.PROP_ACTION,
                "n_actuators": _N_PROPS,
                "amp": prop_team.sine.amp,
                "bias": prop_team.sine.bias,
                "freq_hz": prop_team.sine.freq_hz,
                "rate_hz": _AGENT_RATE_HZ,  # steady push rate for sim channel
            },
        }

    launcher_fns = {
        "launch_actuator": launch_actuator,
        "launch_torque_sensor": launch_torque_sensor,
        "launch_sine_agent": launch_sine_agent,
    }

    reward_fns = build_open_loop_reward_fns(
        torque_topic=Topics.TORQUE_FILTERED,
        # In sim the no-actuation baseline is exactly 0 (motor at rest -> the
        # matched-filter law reports 0 torque), so the reward uses a 0 reference
        # directly and the per-trial calibration below is skipped. On hardware
        # the baseline drifts, so we calibrate it.
        reference_key=TORQUE_REFERENCE_KEY if RUN_ON_HARDWARE else None,
        speed_topic=Topics.MOTOR_SPEED,
    )

    prop_reset_value = (
        prop_team.sine.bias if prop_team is not None else PROP_BASELINE
    )

    # Reset zeros the motor, holds the propellers at their baseline, then lets
    # the rig settle. On hardware we additionally calibrate the torque baseline
    # by waiting for the reading to stabilise. In sim that step is both
    # unnecessary (the baseline is 0) and unworkable: nothing drives the channel
    # during reset, so the matched-filter law's sliding window freezes on the
    # previous episode's torque and a stability wait would never settle.
    reset_spec: list[list[tuple[str, FlowGamesCmd]]] = [
        [
            (
                Nodes.MOTOR,
                FlowGamesCmd(
                    command="set_actuators",
                    data={
                        "actuation_mode": "speed",
                        "values": [0.0],
                        "wait": False,
                    },
                ),
            ),
            (
                Nodes.PROP,
                FlowGamesCmd(
                    command="set_actuators",
                    data={
                        "actuation_mode": "speed",
                        "values": [prop_reset_value] * _N_PROPS,
                        "wait": False,
                    },
                ),
            ),
            (
                Nodes.MOTOR,
                FlowGamesCmd(
                    command="set_actuators",
                    data={
                        "actuation_mode": "position",
                        "values": [0.0],
                        "wait": True,
                    },
                ),
            ),
        ],
        [
            (
                Nodes.ENV,
                FlowGamesCmd(
                    command="sleep",
                    data={"duration": RESET_ENV_SLEEP_S},
                ),
            ),
        ],
    ]
    if not RUN_ON_HARDWARE:
        reset_spec.insert(
            0,
            [
                (
                    Nodes.TORQUE,
                    FlowGamesCmd(command="reset_simulation", data={}),
                ),
            ],
        )
    if RUN_ON_HARDWARE:
        reset_spec.append(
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
                                window_size=_DC_WINDOW_SIZE,
                                stable_after=_DC_STABLE_AFTER_S,
                                stability_range=_DC_STABILITY_RANGE,
                            ),
                        },
                    ),
                ),
            ]
        )

    env_config: dict[str, Any] = {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.PROP: Topics.PROP_CMD,
            Nodes.MOTOR: Topics.MOTOR_CMD,
            Nodes.TORQUE: Topics.TORQUE_CMD,
        },
        "reset_spec": reset_spec,
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": "open_loop_optimization_v0",
    }

    return process_configs, env_config, launcher_fns, reward_fns

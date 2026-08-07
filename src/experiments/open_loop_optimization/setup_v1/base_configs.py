"""Base configuration factory for open_loop_optimization (setup_v1).

A team is a set of motors that share a reward function and a sinusoidal
policy. Each team becomes one FlowGames agent publishing a CAN-ID-keyed
subset command to the shared motors action topic; the actuator applies
subset updates natively so no muxer is needed.

The sine spec on each team is a broadcast default for its motors; a
motor entry may override any of ``amp``, ``bias``, ``freq_hz``,
``max_rpm`` individually.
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
from experiments.open_loop_optimization.common.sim_channel import (
    torque_sensor_config,
)
from experiments.open_loop_optimization.common.sine import (
    SINE_KEYS,
    SineSpec,
    parse_sine,
)
from experiments.open_loop_optimization.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.shared.agents import launch_sine_agent
from experiments.shared.data_collection import collect_torque_reference
from flowgames.actuation import launch_actuator
from flowgames.actuation.units import overlay_scales
from flowgames.environment.types import FlowGamesCmd
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor

# On hardware this sleep lets the water flow stabilize between trials; in
# simulation there is no physical flow to settle, so the wait is pure dead
# time (60s/trial) that makes sweeps needlessly slow.
RESET_ENV_SLEEP_S: float = 60.0 if RUN_ON_HARDWARE else 0.0
TORQUE_REFERENCE_KEY: str = "torque_reference"

# The environment clock paces every team's observation-action loop: an agent
# steps once per tick, so max_steps_per_episode ticks at this rate define the
# episode duration (1800 steps at 30 Hz = 60 s). Without the clock, agents
# with no observation requirements step at RPC speed and exhaust the episode
# budget in seconds (issue #146). The trial config's ``clock`` block can
# override rate and time scale (see common.run_one.run_trial).
CLOCK_TICK_HZ: float = 30.0

_SHARED = "src/experiments/shared/configs"
_VIEWER_CFG: Path = Path(__file__).resolve().parent / "configs" / "viewer.yaml"


@dataclass(frozen=True)
class MotorSpec:
    """Resolved sine parameters for one CAN-addressed motor."""

    id: int
    sine: SineSpec
    max_rpm: float


@dataclass(frozen=True)
class TeamSpec:
    """Resolved team definition."""

    name: str
    reward: str
    motors: tuple[MotorSpec, ...]


def teams_from_config(teams_cfg: dict[str, dict[str, Any]]) -> list[TeamSpec]:
    """Resolve a teams config block into a list of :class:`TeamSpec`.

    Applies broadcast ``sine`` defaults to each motor and lets per-motor
    fields override them. Validates that team names are unique, each
    team has at least one motor, all motor IDs are unique across teams,
    and every sine field is present after resolution.

    Args:
        teams_cfg: Mapping of team name to its config block. Each block
            has a ``reward`` string, an optional broadcast ``sine``
            default dict, and a ``motors`` list of per-motor entries
            (each with an ``id`` and optional sine-field overrides).

    Returns:
        One :class:`TeamSpec` per team, with every motor's sine
        parameters fully resolved.

    Raises:
        ValueError: On any of the above invariants being violated.
    """
    if not teams_cfg:
        raise ValueError("teams config is empty")

    teams: list[TeamSpec] = []
    seen_motor_ids: dict[int, str] = {}

    for name, team_dict in teams_cfg.items():
        reward = team_dict.get("reward")
        if not isinstance(reward, str) or not reward:
            raise ValueError(
                f"team '{name}': 'reward' must be a non-empty string"
            )

        broadcast = dict(team_dict.get("sine", {}))
        motor_entries = team_dict.get("motors", [])
        if not motor_entries:
            raise ValueError(f"team '{name}': must declare at least one motor")

        motors: list[MotorSpec] = []
        for entry in motor_entries:
            if "id" not in entry:
                raise ValueError(f"team '{name}': motor entry missing 'id'")
            motor_id = int(entry["id"])
            if motor_id in seen_motor_ids:
                raise ValueError(
                    f"motor id {motor_id} appears in team '{name}' and "
                    f"team '{seen_motor_ids[motor_id]}'"
                )
            seen_motor_ids[motor_id] = name

            ctx = f"team '{name}' motor {motor_id}"
            sine = parse_sine(
                {k: entry.get(k, broadcast.get(k)) for k in SINE_KEYS},
                context=ctx,
            )
            max_rpm = entry.get("max_rpm", broadcast.get("max_rpm"))
            if max_rpm is None:
                raise ValueError(f"{ctx}: missing 'max_rpm'")
            motors.append(
                MotorSpec(id=motor_id, sine=sine, max_rpm=float(max_rpm))
            )

        teams.append(TeamSpec(name=name, reward=reward, motors=tuple(motors)))

    return teams


def team_agent_id(team_name: str) -> str:
    """Stable agent identifier for a team.

    Args:
        team_name: Name of the team to derive the agent id from.

    Returns:
        The agent identifier string for the team.
    """
    return f"team_{team_name}"


def build_viewer_config(teams: list[TeamSpec]) -> dict[str, Any]:
    """Viewer config for a v1 trial: torque plus one panel per motor.

    The static parts (ports, rates, the torque panel) come from
    ``configs/viewer.yaml``; the motor panels are generated here so they
    follow the trial's team preset. Each reads the measured speed at its
    motor's index in the actuator's feedback array -- every team's motors,
    in team order, exactly as :func:`build_base_configs` configures the
    node -- on an RPM axis (see :func:`overlay_scales`).

    A one-team trial also overlays the commanded speed on each panel. Every
    team publishes to the same motors action topic, so with two or more the
    environment caches whichever team wrote last, under that team's own
    motor order: the value cannot be attributed to a motor, and those
    trials plot the measured speed alone.

    Args:
        teams: Resolved teams whose motors each get a panel.

    Returns:
        The viewer config dict, ready to serve.
    """
    config = dict(gg.load_configuration(str(_VIEWER_CFG)))
    attributable_command = len(teams) == 1
    panels: list[dict[str, Any]] = list(config.get("panels", []))
    for position, (team, motor) in enumerate(
        (t, m) for t in teams for m in t.motors
    ):
        cmd_scale, fb_scale = overlay_scales(motor.max_rpm)
        series: list[dict[str, Any]] = []
        if attributable_command:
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
        panels.append(
            {"name": f"{team.name} {motor.id}", "unit": "rpm", "series": series}
        )
    config["panels"] = panels
    return config


def build_base_configs(teams: list[TeamSpec]) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Build env/process/launcher/reward configs from a resolved team list.

    Args:
        teams: Resolved team specs whose motors define the actuator
            config and one sine agent per team.

    Returns:
        process_configs, env_config, launcher_fns, reward_fns
    """
    all_motors: list[MotorSpec] = [m for t in teams for m in t.motors]
    motor_ids = [m.id for m in all_motors]
    max_actuation_speed = [m.max_rpm for m in all_motors]

    process_configs: dict[str, dict[str, Any]] = {
        Nodes.MOTORS: {
            "type": "motors",
            "launch_fn_name": "launch_actuator",
            "config": {
                **gg.load_configuration(f"{_SHARED}/myactuator.yaml"),
                "motor_ids": motor_ids,
                "max_actuation_speed": max_actuation_speed,
            },
        },
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": torque_sensor_config(_SHARED),
        },
    }

    for team in teams:
        agent_id = team_agent_id(team.name)
        process_configs[agent_id] = {
            "type": "agent",
            "launch_fn_name": "launch_sine_agent",
            "config": {
                "agent_id": agent_id,
                "action_topic": Topics.MOTOR_ACTION,
                "n_actuators": len(team.motors),
                "motor_ids": [m.id for m in team.motors],
                "amp": [m.sine.amp for m in team.motors],
                "bias": [m.sine.bias for m in team.motors],
                "freq_hz": [m.sine.freq_hz for m in team.motors],
                # Gated on the environment clock, sampled at the
                # published simulated time. Without a command_hz the
                # agent acts on every tick; with one it acts at that
                # rate and the clock only bounds the loop.
                "clock_topic": Topics.CLOCK,
                "tick_hz": CLOCK_TICK_HZ,
            },
        }

    launcher_fns = {
        "launch_actuator": launch_actuator,
        "launch_torque_sensor": launch_torque_sensor,
        "launch_sine_agent": launch_sine_agent,
    }

    reward_fns = build_open_loop_reward_fns(
        torque_topic=Topics.TORQUE_FILTERED,
        # In sim the no-actuation baseline is exactly 0 (motors at rest ->
        # the wake-coupled law reports 0 torque), so the reward uses a 0
        # reference directly and the per-trial calibration below is
        # skipped. On hardware the baseline drifts, so we calibrate it.
        reference_key=TORQUE_REFERENCE_KEY if RUN_ON_HARDWARE else None,
        speed_topic=Topics.MOTOR_SPEED,
    )

    # String keys: these dicts are msgpack-serialized over tinyros, and msgpack
    # rejects integer map keys (strict_map_key). The actuator parses the keys
    # back to int motor IDs via _to_actuation_command.
    reset_zeros = {str(m.id): 0.0 for m in all_motors}
    reset_baseline = {str(m.id): m.sine.bias for m in all_motors}

    env_config: dict[str, Any] = {
        "env_node_name": Nodes.ENV,
        "clock": {"topic": Topics.CLOCK, "tick_hz": CLOCK_TICK_HZ},
        "command_topics": {
            Nodes.MOTORS: Topics.MOTORS_CMD,
            Nodes.TORQUE: Topics.TORQUE_CMD,
        },
        "reset_spec": [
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
                        data={"duration": RESET_ENV_SLEEP_S},
                    ),
                ),
            ],
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": "open_loop_optimization",
    }
    if RUN_ON_HARDWARE:
        # Hardware only: the torque baseline drifts, so calibrate it every
        # reset by waiting for the reading to stabilise. In sim the
        # baseline is exactly 0 (the water-channel law reports 0 torque
        # for motors at rest) and the channel is quiet during reset, so a
        # stability wait would idle on stale readings instead of settling.
        env_config["reset_spec"].append(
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
    else:
        env_config["reset_spec"].insert(
            0,
            [
                (
                    Nodes.TORQUE,
                    FlowGamesCmd(command="reset_simulation", data={}),
                ),
            ],
        )

    return process_configs, env_config, launcher_fns, reward_fns

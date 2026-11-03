r"""Build configs for the setup_v0 replay experiment.

Defines the process/env/launcher/reward configs for open-loop replay
of pre-recorded trajectories on setup_v0 hardware (3 Apisqueen
propellers + 1 Maxon EPOS2 cylinder motor). A replay agent is launched
per active actuator topic (propellers and/or cylinder) and streams
commands from a file.

See :mod:`experiments.replay.shared.agents.replay` for the trajectory file
formats and temporization semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from experiments.replay.setup_v0.configs.network import Nodes, Topics
from experiments.replay.shared.agents.replay import launch_replay_agent
from experiments.shared.composition import load_shared_config
from experiments.shared.rewards import reward_zero
from flowgames.actuation import launch_actuator
from flowgames.environment.types import FlowGamesCmd
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor

_N_PROPS: int = 3
_N_CYLINDER: int = 1
RESET_SLEEP_S: float = 5.0

PROP_AGENT_ID: str = "replay_prop"
MOTOR_AGENT_ID: str = "replay_motor"
ZERO_REWARD: str = "zero_reward"


@dataclass(frozen=True)
class ReplaySpec:
    """Resolved config for one replay agent."""

    trajectory_path: str
    motor_names: tuple[str, ...]
    motor_ids: tuple[int, ...]
    rate_hz: float | None = None
    on_exhausted: str = "stop"


def spec_from_section(
    section: dict[str, Any] | None,
    *,
    expected_n: int,
    kind: str,
) -> ReplaySpec | None:
    """Resolve a Hydra config section into a :class:`ReplaySpec`.

    Args:
        section: The Hydra config section (``cfg.props`` or
            ``cfg.motor``) or ``None`` when disabled.
        expected_n: Required number of motors for this actuator kind.
        kind: Human-readable kind name (used for error messages).

    Returns:
        A :class:`ReplaySpec`, or ``None`` when the section is missing or
        its ``trajectory_path`` is unset -- a group without a trajectory
        is simply not replayed.

    Raises:
        ValueError: On missing required fields or count mismatches.
    """
    if section is None or section.get("trajectory_path") is None:
        return None
    try:
        trajectory_path = str(section["trajectory_path"])
        motor_names = tuple(str(n) for n in section["motor_names"])
        motor_ids = tuple(int(i) for i in section["motor_ids"])
    except KeyError as exc:
        raise ValueError(f"{kind} replay: missing key {exc}") from None
    if len(motor_names) != expected_n:
        raise ValueError(
            f"{kind} replay: expected {expected_n} motor_names, "
            f"got {len(motor_names)}"
        )
    if len(motor_ids) != expected_n:
        raise ValueError(
            f"{kind} replay: expected {expected_n} motor_ids, "
            f"got {len(motor_ids)}"
        )
    rate_hz = section.get("rate_hz")
    return ReplaySpec(
        trajectory_path=trajectory_path,
        motor_names=motor_names,
        motor_ids=motor_ids,
        rate_hz=float(rate_hz) if rate_hz is not None else None,
        on_exhausted=str(section.get("on_exhausted", "stop")),
    )


def build_configs(
    *,
    prop_spec: ReplaySpec | None,
    motor_spec: ReplaySpec | None,
    n_episodes: int,
    max_steps_per_episode: int,
    training_run_name: str,
    experiment_name: str,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
]:
    """Build the process/env/launcher/reward configs plus the agent game map.

    At least one of ``prop_spec`` or ``motor_spec`` must be non-None.
    """
    if prop_spec is None and motor_spec is None:
        raise ValueError(
            "At least one of prop_spec/motor_spec must be provided"
        )

    process_configs: dict[str, dict[str, Any]] = {
        Nodes.PROP: {
            "type": "propellers",
            "launch_fn_name": "launch_actuator",
            "config": load_shared_config("apisqueen"),
        },
        Nodes.MOTOR: {
            "type": "cylinder_motor",
            "launch_fn_name": "launch_actuator",
            "config": load_shared_config("maxon"),
        },
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": load_shared_config("torque_sensor"),
        },
    }

    game: dict[str, str] = {}

    if prop_spec is not None:
        process_configs[PROP_AGENT_ID] = {
            "type": "agent",
            "launch_fn_name": "launch_replay_agent",
            "config": _agent_config(
                agent_id=PROP_AGENT_ID,
                action_topic=Topics.PROP_ACTION,
                spec=prop_spec,
            ),
        }
        game[PROP_AGENT_ID] = ZERO_REWARD

    if motor_spec is not None:
        process_configs[MOTOR_AGENT_ID] = {
            "type": "agent",
            "launch_fn_name": "launch_replay_agent",
            "config": _agent_config(
                agent_id=MOTOR_AGENT_ID,
                action_topic=Topics.MOTOR_ACTION,
                spec=motor_spec,
            ),
        }
        game[MOTOR_AGENT_ID] = ZERO_REWARD

    launcher_fns: dict[str, Any] = {
        "launch_actuator": launch_actuator,
        "launch_torque_sensor": launch_torque_sensor,
        "launch_replay_agent": launch_replay_agent,
    }
    reward_fns: dict[str, Any] = {ZERO_REWARD: reward_zero}

    env_config: dict[str, Any] = {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.PROP: Topics.PROP_CMD,
            Nodes.MOTOR: Topics.MOTOR_CMD,
            Nodes.TORQUE: Topics.TORQUE_CMD,
        },
        "reset_spec": [
            [
                (
                    Nodes.MOTOR,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "values": [0.0] * _N_CYLINDER,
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
                            "values": [0.0] * _N_PROPS,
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
                        data={"duration": RESET_SLEEP_S},
                    ),
                ),
            ],
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": n_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }

    return process_configs, env_config, launcher_fns, reward_fns, game


def _agent_config(
    *,
    agent_id: str,
    action_topic: str,
    spec: ReplaySpec,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "agent_id": agent_id,
        "env_node_name": Nodes.ENV,
        "action_topic": action_topic,
        "trajectory_path": spec.trajectory_path,
        "motor_names": list(spec.motor_names),
        "motor_ids": list(spec.motor_ids),
        "on_exhausted": spec.on_exhausted,
    }
    if spec.rate_hz is not None:
        cfg["rate_hz"] = spec.rate_hz
    return cfg

r"""Build configs for the setup_v1 replay experiment.

Setup v1 uses a single MyActuator CAN bus where every motor is
addressed by its CAN id. One replay agent publishes a CAN-id-keyed
command dict on the shared motors action topic; the actuator applies
subset updates natively.

The Hydra config declares the full motor list (CAN ids,
``max_actuation_speed`` per motor) and a single trajectory spec keyed
by logical motor names. The names are mapped 1:1 to CAN ids in the
same order.

See :mod:`experiments.replay.common.agents.replay` for trajectory file
formats and temporization semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import goggles as gg

from experiments.replay.common.agents.replay import launch_replay_agent
from experiments.replay.setup_v1.configs.network import Nodes, Topics
from experiments.shared.rewards import reward_zero
from flowgames.actuation import launch_actuator
from flowgames.environment.types import FlowGamesCmd
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor

_SHARED_CFG_DIR: str = "src/experiments/shared/configs"
RESET_SLEEP_S: float = 5.0

REPLAY_AGENT_ID: str = "replay"
ZERO_REWARD: str = "zero_reward"


@dataclass(frozen=True)
class MotorLayout:
    """Resolved motor layout for a replay run."""

    motor_ids: tuple[int, ...]
    motor_names: tuple[str, ...]
    max_actuation_speed: tuple[float, ...]

    @property
    def n_motors(self) -> int:
        """Number of motors in this layout."""
        return len(self.motor_ids)


@dataclass(frozen=True)
class ReplaySpec:
    """Resolved config for the single replay agent."""

    trajectory_path: str
    layout: MotorLayout
    rate_hz: float | None = None
    on_exhausted: str = "stop"


def resolve_spec(
    *,
    motors: list[dict[str, Any]],
    trajectory_path: str,
    rate_hz: float | None,
    on_exhausted: str,
) -> ReplaySpec:
    """Resolve the Hydra-side config into a :class:`ReplaySpec`.

    Args:
        motors: List of per-motor entries with keys ``id``, ``name``,
            ``max_rpm``.
        trajectory_path: Path to the trajectory file.
        rate_hz: Fixed tick rate (Hz) or ``None`` for per-event mode.
        on_exhausted: ``"stop"`` (default), ``"hold"``, or ``"loop"``
            once the trajectory ends.

    Raises:
        ValueError: On empty ``motors`` or missing keys.
    """
    if not motors:
        raise ValueError("replay: 'motors' must contain at least one entry")
    motor_ids: list[int] = []
    motor_names: list[str] = []
    max_actuation_speed: list[float] = []
    seen: set[int] = set()
    for entry in motors:
        try:
            motor_id = int(entry["id"])
            name = str(entry["name"])
            max_rpm = float(entry["max_rpm"])
        except KeyError as exc:
            raise ValueError(f"replay motor entry missing key {exc}") from None
        if motor_id in seen:
            raise ValueError(f"replay: duplicate motor id {motor_id}")
        seen.add(motor_id)
        motor_ids.append(motor_id)
        motor_names.append(name)
        max_actuation_speed.append(max_rpm)
    layout = MotorLayout(
        motor_ids=tuple(motor_ids),
        motor_names=tuple(motor_names),
        max_actuation_speed=tuple(max_actuation_speed),
    )
    return ReplaySpec(
        trajectory_path=trajectory_path,
        layout=layout,
        rate_hz=rate_hz,
        on_exhausted=on_exhausted,
    )


def build_configs(
    *,
    spec: ReplaySpec,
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
    """Build the process/env/launcher/reward configs plus the agent game map."""
    layout = spec.layout
    # String keys: msgpack (tinyros wire) rejects integer map keys; the
    # actuator parses them back to int motor IDs via _to_actuation_command.
    reset_zeros = {str(mid): 0.0 for mid in layout.motor_ids}

    motors_config: dict[str, Any] = {
        **gg.load_configuration(f"{_SHARED_CFG_DIR}/myactuator.yaml"),
        "motor_ids": list(layout.motor_ids),
        "max_actuation_speed": list(layout.max_actuation_speed),
    }

    agent_cfg: dict[str, Any] = {
        "agent_id": REPLAY_AGENT_ID,
        "action_topic": Topics.MOTOR_ACTION,
        "trajectory_path": spec.trajectory_path,
        "motor_names": list(layout.motor_names),
        "motor_ids": list(layout.motor_ids),
        "on_exhausted": spec.on_exhausted,
    }
    if spec.rate_hz is not None:
        agent_cfg["rate_hz"] = spec.rate_hz

    process_configs: dict[str, dict[str, Any]] = {
        Nodes.MOTORS: {
            "type": "motors",
            "launch_fn_name": "launch_actuator",
            "config": motors_config,
        },
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": f"{_SHARED_CFG_DIR}/torque_sensor.yaml",
        },
        REPLAY_AGENT_ID: {
            "type": "agent",
            "launch_fn_name": "launch_replay_agent",
            "config": agent_cfg,
        },
    }

    launcher_fns: dict[str, Any] = {
        "launch_actuator": launch_actuator,
        "launch_torque_sensor": launch_torque_sensor,
        "launch_replay_agent": launch_replay_agent,
    }
    reward_fns: dict[str, Any] = {ZERO_REWARD: reward_zero}
    game: dict[str, str] = {REPLAY_AGENT_ID: ZERO_REWARD}

    env_config: dict[str, Any] = {
        "env_node_name": Nodes.ENV,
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

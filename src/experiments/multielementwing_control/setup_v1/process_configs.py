"""Process configs builder for multielementwing_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from experiments.multielementwing_control.setup_v1.build_config import (
    PropellerLayout,
)
from experiments.multielementwing_control.setup_v1.configs import (
    dreamer_agent,
)
from experiments.multielementwing_control.setup_v1.configs.agents import (
    Agents,
)
from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.shared.composition import deep_merge, load_shared_config


def _multielementwing_config(
    values: Mapping[str, Any], control_hz: float
) -> dict[str, Any]:
    """Load the shared multielementwing config with the experiment's values.

    Args:
        values: The experiment's ``multielementwing`` section (home pose,
            bands, tare).
        control_hz: Rate the feedback is published at.

    Returns:
        The node config dict.
    """
    cfg = deep_merge(load_shared_config("multielementwing"), dict(values))
    cfg["sampling_hz"] = control_hz
    return cfg


def _motors_config(
    layout: PropellerLayout, control_hz: float
) -> dict[str, Any]:
    """Load the MyActuator config with the propellers of the preset.

    Args:
        layout: The propeller layout.
        control_hz: Rate the speeds are published at.

    Returns:
        The node config dict.
    """
    cfg = load_shared_config("myactuator")
    cfg["motor_ids"] = list(layout.motor_ids)
    cfg["max_actuation_speed"] = list(layout.max_actuation_speed)
    cfg["sampling_hz"] = control_hz
    return cfg


def build_process_configs(
    *,
    active_elements: int,
    layout: PropellerLayout,
    control_hz: float,
    multielementwing: Mapping[str, Any],
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
    dreamer_configs: Sequence[str],
    dreamer_overrides: Mapping[str, Any] | None = None,
    model_load_path: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs of a multielementwing_control run.

    Args:
        active_elements: Number of active elements the agent commands and
            observes.
        layout: The propeller layout.
        control_hz: Rate of the observation and of both actuator nodes'
            feedback.
        multielementwing: The experiment's ``multielementwing`` section.
        max_episodes: Number of training episodes.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path where the trained model is saved.
        logdir: Directory for Dreamer training logs.
        dreamer_configs: Dreamer config blocks merged in order.
        dreamer_overrides: Dotted Dreamer config keys applied last.
        model_load_path: Optional checkpoint of a previous run to resume
            from.

    Returns:
        Mapping from node name to its process config (multielementwing,
        propellers, filter bank and the Dreamer agent).
    """
    return {
        Nodes.MULTIELEMENTWING: {
            "type": "multielementwing",
            "launch_fn_name": "launch_actuator",
            "config": _multielementwing_config(multielementwing, control_hz),
        },
        Nodes.MOTORS: {
            "type": "motors",
            "launch_fn_name": "launch_actuator",
            "config": _motors_config(layout, control_hz),
        },
        Nodes.FILTER: {
            "type": "filter_bank",
            "launch_fn_name": "launch_filter_bank",
            "config": {
                "active_elements": active_elements,
                "output_topic": Topics.OBSERVATION,
                "sampling_hz": control_hz,
                "publish": True,
                "log": True,
            },
        },
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": "launch_dreamer_agent",
            "config": dreamer_agent.build_dreamer_agent_config(
                active_elements=active_elements,
                max_episodes=max_episodes,
                max_steps_per_episode=max_steps_per_episode,
                model_save_path=model_save_path,
                logdir=logdir,
                dreamer_configs=dreamer_configs,
                dreamer_overrides=dreamer_overrides,
                model_load_path=model_load_path,
            ),
        },
    }

"""Tests for selecting Dreamer config blocks from the experiment config.

``agent.dreamer_configs`` and ``agent.dreamer_overrides`` flow from the
Hydra agent config through both setups' process-config builders into the
Dreamer agent config, where the launcher resolves them against the
DreamerV3 submodule's ``configs.yaml`` and the FlowGames overlay.
"""

from __future__ import annotations

from typing import Any

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.drag_control.setup_v0.process_configs import (
    build_process_configs as build_process_configs_v0,
)
from experiments.drag_control.setup_v1.process_configs import (
    build_process_configs as build_process_configs_v1,
)
from experiments.shared.agent_builders import DEFAULT_DREAMER_CONFIGS
from experiments.shared.motor_layout import build_motor_layout


def _dreamer_agent_config(setup: str, **kwargs: Any) -> dict[str, Any]:
    """Build the Dreamer agent config of a setup's process configs.

    Args:
        setup: ``"setup_v0"`` or ``"setup_v1"``.
        **kwargs: Extra keyword arguments for the process-config builder.

    Returns:
        The ``config`` payload of the Dreamer agent process.
    """
    common: dict[str, Any] = dict(
        agent_type="dreamer",
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=2,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
        **kwargs,
    )
    if setup == "setup_v0":
        configs = build_process_configs_v0(**common)
    else:
        layout = build_motor_layout(
            prop_ids=[19, 20],
            prop_speeds_rpm=[150.0, -150.0],
            cylinder_ids=[1],
            cylinder_max_rpm=150.0,
        )
        configs = build_process_configs_v1(layout=layout, **common)
    return configs["agent0"]["config"]


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_default_selection_when_omitted(setup: str) -> None:
    """Without a selection the shared default blocks apply, unmodified."""
    config = _dreamer_agent_config(setup)
    assert "model_save_path" not in config, "Dreamer saves under logdir"
    assert config["dreamer_configs"] == list(
        DEFAULT_DREAMER_CONFIGS
    ), "The default selection is the FlowGames task on the 25M model"
    assert (
        config["dreamer_overrides"] == {}
    ), "No overrides apply unless the run asks for them"


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_selection_and_overrides_reach_the_agent_config(setup: str) -> None:
    """Blocks and overrides pass through the builders untouched."""
    config = _dreamer_agent_config(
        setup,
        dreamer_configs=["flowgames", "size12m", "policy_sync_episode"],
        dreamer_overrides={"jax.policy_sync_steps": 5},
    )
    assert config["dreamer_configs"] == [
        "flowgames",
        "size12m",
        "policy_sync_episode",
    ], "The selected blocks must reach the Dreamer launcher in order"
    assert config["dreamer_overrides"] == {
        "jax.policy_sync_steps": 5
    }, "The overrides must reach the Dreamer launcher unchanged"


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_selection_composes_from_the_cli(setup: str) -> None:
    """The documented overrides are real keys of the Hydra agent config."""
    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=dreamer",
                "agent.dreamer_configs=[flowgames,size12m,policy_sync_episode]",
                "+agent.dreamer_overrides.jax.policy_sync_mode=steps",
                "+agent.dreamer_overrides.jax.policy_sync_steps=50",
            ],
        )
    assert [str(name) for name in cfg.agent.dreamer_configs] == [
        "flowgames",
        "size12m",
        "policy_sync_episode",
    ], "agent.dreamer_configs must be a real list-valued config key"
    overrides = OmegaConf.to_container(cfg.agent.dreamer_overrides)
    assert overrides == {
        "jax": {"policy_sync_mode": "steps", "policy_sync_steps": 50}
    }, "Nested CLI overrides compose into the dict the runner applies"

"""Contract tests for drag_control setup_v1 cylinder-only actuation.

Pins the design that the RL agent commands **only the cylinders** while the
propellers hold their reset baseline:

- ``build_motor_layout`` orders motors cylinders-then-propellers, so the
  agent's width-``n_cylinders`` action (applied positionally by the unified
  MyActuator node) addresses exactly the cylinders.
- The PPO / Dreamer agent configs advertise an action of size
  ``n_cylinders`` (not ``n_props + n_cylinders``), a matching
  previous-action observation, and a motor-speed observation as wide as
  the unified node's published array (one entry per motor).
- End-to-end through the real sim MyActuator: after the reset baseline is
  applied and the agent then sends a width-``n_cylinders`` command, the
  propeller channels remain at their baseline RPM (only the cylinders move).

Without this contract a fresh policy would drive the propellers toward 0 RPM
and reward-hack ``drag_reduction`` by slowing propellers instead of actuating
the cylinders.
"""

from __future__ import annotations

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from experiments.drag_control.setup_v1 import run as run_module
from experiments.drag_control.setup_v1.configs.dreamer_agent import (
    build_dreamer_agent_config,
)
from experiments.drag_control.setup_v1.configs.network import Topics
from experiments.drag_control.setup_v1.configs.ppo_agent import (
    build_ppo_agent_config,
)
from experiments.drag_control.shared.agents_config import (
    drag_control_observations,
)
from experiments.shared.motor_layout import MotorLayout, build_motor_layout
from flowgames.actuation.controller import ActuationController
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.sim.myactuator import ActuatorSimMyActuator

# One cylinder + three propellers: the canonical setup_v1 layout, with
# CAN ids following the dashboard convention (cylinders 1-18, propellers
# 19-24). Propeller speeds are chosen with mixed signs so their reset
# biases are unambiguous (+1 / -1) and distinct from the cylinder's 0.0
# baseline.
_PROP_IDS = [19, 20, 21]
_PROP_SPEEDS = [300.0, -300.0, 300.0]
_PROP_BIASES = [1.0, -1.0, 1.0]
_CYLINDER_IDS = [1]
_CYLINDER_MAX_RPM = 150.0
# An arbitrary flow grid shape for the agent-config assertions.
_FLOW_SHAPE = (16, 16, 2)


def _layout(cylinder_ids: list[int] = _CYLINDER_IDS) -> MotorLayout:
    """Build the canonical setup_v1 layout for the tests.

    Args:
        cylinder_ids: CAN ids of the cylinders (defaults to a single cylinder).

    Returns:
        The resolved ``MotorLayout``.
    """
    return build_motor_layout(
        prop_ids=_PROP_IDS,
        prop_speeds_rpm=_PROP_SPEEDS,
        cylinder_ids=cylinder_ids,
        cylinder_max_rpm=_CYLINDER_MAX_RPM,
    )


def test_layout_orders_cylinders_before_propellers() -> None:
    """motor_ids / speeds / baselines are ordered cylinders-then-propellers."""
    layout = _layout()

    assert (
        layout.motor_ids == _CYLINDER_IDS + _PROP_IDS
    ), "Motor ids must list the cylinders before the propellers."
    # Cylinders carry the cylinder max speed and a 0.0 baseline; propellers
    # follow with their |speed| max and signed bias baseline.
    assert layout.max_actuation_speed == [
        _CYLINDER_MAX_RPM,
        300.0,
        300.0,
        300.0,
    ], "Max speeds must follow the cylinders-then-propellers order."
    assert layout.reset_baseline == [
        0.0,
        *_PROP_BIASES,
    ], "Baselines must be 0.0 for cylinders, signed biases for propellers."
    assert layout.n_cylinders == 1, "One cylinder was requested."
    assert layout.n_props == 3, "Three propellers were requested."
    assert layout.n_total == 4, "The total must count every motor."


@pytest.mark.parametrize("cylinder_ids", [[1], [1, 2], [1, 2, 3]])
def test_agent_action_size_is_cylinder_count(
    cylinder_ids: list[int],
) -> None:
    """Both agent configs advertise an action of size ``n_cylinders``."""
    layout = _layout(cylinder_ids)
    n_cylinders = len(cylinder_ids)

    for cfg in (
        build_ppo_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            observations=frozenset({"torque.filtered", "vision.flow"}),
            flow_shape=_FLOW_SHAPE,
            max_episodes=1,
            max_steps_per_episode=1,
            train_epochs_per_episode=7,
            train_batch_size=32,
            model_save_path="/tmp/model",
        ),
        build_dreamer_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            observations=frozenset({"torque.filtered", "vision.flow"}),
            flow_shape=_FLOW_SHAPE,
            max_episodes=1,
            max_steps_per_episode=1,
            model_save_path="/tmp/model",
            logdir="/tmp/logs",
        ),
    ):
        env_wrapper = cfg["env_wrapper_config"]
        if "train_epochs_per_episode" in cfg:
            assert (
                cfg["train_epochs_per_episode"] == 7
            ), "The train_epochs_per_episode must reach the agent."
            assert (
                cfg["train_batch_size"] == 32
            ), "The train_batch_size must reach the agent."
            assert (
                "n_steps" not in cfg
            ), "The agent config must not have the old n_steps key."
            assert (
                "n_epochs" not in cfg
            ), "The agent config must not have the old n_epochs key."
            assert (
                "batch_size" not in cfg
            ), "The agent config must not have the old batch_size key."
        action_desc = env_wrapper["action_descriptions"][Topics.MOTOR_ACTION]
        assert (
            action_desc["size"] == n_cylinders
        ), "The agent action must span exactly the cylinders."
        # Previous-action observation matches the action width, not n_total.
        assert env_wrapper["obs_shapes"][Topics.PREVIOUS_ACTION] == (
            n_cylinders,
        ), "The previous-action observation must match the action width."
        # The unified node publishes one speed entry per motor, so the
        # declared observation must be n_total wide, not one.
        assert env_wrapper["obs_shapes"][Topics.MOTOR_SPEED] == (
            layout.n_total,
        ), "The motor-speed observation must span every motor on the bus."
        assert (
            env_wrapper["obs_shapes"][Topics.VISION_FLOW] == _FLOW_SHAPE
        ), "The flow observation must follow the composed vision config."


def _sim_actuator(layout: MotorLayout) -> ActuatorSimMyActuator:
    """Build a sim MyActuator wired with the layout's ids and speeds.

    Args:
        layout: Resolved motor layout supplying motor ids / max speeds.

    Returns:
        A simulated MyActuator whose feedback is the applied command in RPM.
    """
    config = ActuatorConfigMyActuator(
        actuator_model="MyActuator",
        actuation_mode="speed",
        motor_ids=tuple(layout.motor_ids),
        max_actuation_speed=tuple(layout.max_actuation_speed),
    )
    return ActuatorSimMyActuator(config)


def test_agent_step_leaves_propellers_at_baseline() -> None:
    """After reset + an agent command, propeller channels hold their baseline.

    Reproduces the real command path: the reset publishes the full-width
    baseline positionally, then the agent publishes a width-``n_cylinders``
    action. The sim tracker reports feedback in RPM, so the propellers must
    still read their baseline RPM (``bias * max``) while only the cylinder
    moves.
    """
    layout = _layout()
    actuator = _sim_actuator(layout)

    # Reset: full-width baseline, applied positionally (i -> motor_ids[i]).
    reset_cmd = ActuationController._to_actuation_command(
        np.array(layout.reset_baseline)
    )
    actuator.apply(reset_cmd)

    baseline_feedback = actuator.get_feedback()
    # cylinder: 0.0 * 150; propellers: bias * 300.
    np.testing.assert_allclose(baseline_feedback, [0.0, 300.0, -300.0, 300.0])

    # Agent step: a single cylinder command (width n_cylinders == 1).
    agent_action = np.array([0.5])
    action_cmd = ActuationController._to_actuation_command(agent_action)
    actuator.apply(action_cmd)

    feedback = actuator.get_feedback()
    # The cylinder moved to 0.5 * 150 = 75 RPM; the propellers are untouched.
    assert feedback[0] == pytest.approx(
        0.5 * _CYLINDER_MAX_RPM
    ), "The cylinder must follow the agent command."
    np.testing.assert_allclose(feedback[1:], [300.0, -300.0, 300.0])


@pytest.mark.parametrize(
    ("observations", "captures"),
    [("[torque,flow]", True), ("[torque]", False)],
)
def test_storage_captures_payloads_locally_only_with_flow(
    observations: str, captures: bool
) -> None:
    """Pairs and fields are captured, off W&B, only when flow is observed."""
    with initialize_config_module(
        config_module="experiments.drag_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=["agent=dreamer", f"agent.observations={observations}"],
        )
    vision = run_module.vision_overrides_from_config(
        cfg,
        drag_control_observations(topics=Topics, names=cfg.agent.observations),
    )
    if captures:
        assert vision["log_full_s"] == {
            "image": 0.1,
            "flow": 0.1,
        }, f"Expected 0.1 s capture, got {vision['log_full_s']}"
        assert (
            vision["log_full_wandb"] is False
        ), "drag_control's captured payloads must stay out of W&B"
    else:
        assert (
            "log_full_s" not in vision
        ), "A torque-only run must not capture pairs (it has no camera)"

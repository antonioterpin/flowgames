"""Tests for the drag_control model save/load/resume plumbing.

``agent.load_model`` and ``agent.eval`` flow from the Hydra config
through the process-config builders into the agent config: PPO can
evaluate or resume a saved model, Dreamer can resume from or evaluate a
checkpoint, and the unsupported combinations fail fast instead of training
a fresh model silently.
"""

from __future__ import annotations

from typing import Any

import pytest
from hydra import compose, initialize_config_module

from experiments.drag_control.setup_v0.process_configs import (
    build_process_configs as build_process_configs_v0,
)
from experiments.drag_control.setup_v1.process_configs import (
    build_process_configs as build_process_configs_v1,
)
from experiments.shared.experiment_lifecycle import wandb_enabled_from_env
from experiments.shared.motor_layout import build_motor_layout


def test_v0_ppo_config_carries_load_and_eval() -> None:
    """The PPO agent config carries the load path and the eval flag."""
    configs = build_process_configs_v0(
        agent_type="ppo",
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=2,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
        train_epochs_per_episode=7,
        train_batch_size=32,
        agent_load_model="/runs/prev/model.zip",
        agent_eval=True,
    )
    agent = configs["agent0"]["config"]
    assert (
        agent["model_load_path"] == "/runs/prev/model.zip"
    ), "The load path must reach the agent config."
    assert agent["eval_only"] is True, "The eval flag must reach the agent."
    assert (
        agent["train_epochs_per_episode"] == 7
    ), "The train_epochs_per_episode must reach the agent."
    assert (
        agent["train_batch_size"] == 32
    ), "The train_batch_size must reach the agent."
    assert (
        "n_steps" not in agent
    ), "The agent config must not have the old n_steps key."
    assert (
        "n_epochs" not in agent
    ), "The agent config must not have the old n_epochs key."
    assert (
        "batch_size" not in agent
    ), "The agent config must not have the old batch_size key."

    fresh = build_process_configs_v0(
        agent_type="ppo",
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=2,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
    )
    agent = fresh["agent0"]["config"]
    assert (
        agent["model_load_path"] is None
    ), "Without the flag a run must not load a model."
    assert (
        agent["eval_only"] is False
    ), "Without the flag a run trains, as before."


def test_v1_dreamer_resumes_and_evaluates_checkpoints() -> None:
    """Dreamer resumes from a checkpoint, and evaluation runs eval_only."""
    layout = build_motor_layout(
        prop_ids=[19, 20],
        prop_speeds_rpm=[150.0, -150.0],
        cylinder_ids=[1],
        cylinder_max_rpm=150.0,
    )
    configs = build_process_configs_v1(
        agent_type="dreamer",
        layout=layout,
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=2,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
        agent_load_model="/runs/prev/checkpoint.ckpt",
    )
    assert (
        configs["agent0"]["config"]["model_load_path"]
        == "/runs/prev/checkpoint.ckpt"
    ), "The resume checkpoint must reach the dreamer config."
    assert configs["agent0"]["config"]["save_every"] == 0, (
        "The wall-clock checkpoint timer must stay off: dreamer saves "
        "on episode resets (latest and best), not every N seconds."
    )

    kwargs: dict[str, Any] = dict(
        agent_type="dreamer",
        layout=layout,
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=2,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
        agent_eval=True,
    )
    with pytest.raises(ValueError, match=r"needs agent\.load_model"):
        build_process_configs_v1(**kwargs)
    agent = build_process_configs_v1(
        **kwargs, agent_load_model="/runs/prev/logs/ckpt"
    )["agent0"]["config"]
    assert (
        agent["dreamer_overrides"]["script"] == "eval_only"
    ), "Evaluation runs the checkpoint's policy without training."
    assert (
        agent["model_load_path"] == "/runs/prev/logs/ckpt"
    ), "Evaluation loads the given checkpoint."


def test_v0_sac_config_carries_episode_training_options() -> None:
    """SAC config carries its training options and the eval switch."""
    configs = build_process_configs_v0(
        agent_type="sac",
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=3,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
        train_batch_size=32,
        sac_learning_starts=7,
        sac_gradient_steps=-1,
        sac_buffer_size=5000,
        agent_load_model="/runs/prev/model.zip",
    )
    agent = configs["agent0"]["config"]
    assert (
        agent["total_timesteps"] == 30
    ), "SAC's timestep budget must cover every configured episode step."
    assert (
        agent["batch_size"] == 32
    ), "The configured SAC minibatch size must reach the agent."
    assert (
        agent["learning_starts"] == 7
    ), "The configured SAC warm-up threshold must reach the agent."
    assert (
        agent["gradient_steps"] == -1
    ), "SAC must preserve the per-rollout gradient-step sentinel."
    assert agent["train_freq"] == (
        1,
        "episode",
    ), "The default SAC schedule trains once per physical episode."
    assert (
        agent["buffer_size"] == 5000
    ), "The configured replay capacity must reach the agent."
    assert (
        agent["model_load_path"] == "/runs/prev/model.zip"
    ), "The SAC resume model path must reach the agent config."
    assert (
        agent["eval_only"] is False
    ), "Without the flag a SAC run trains (and restores replay on resume)."
    assert (
        configs["agent0"]["launch_fn_name"] == "launch_sac_agent"
    ), "Selecting SAC must dispatch to the SAC launcher."

    evaluating = build_process_configs_v0(
        agent_type="sac",
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=3,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
        agent_load_model="/runs/prev/model_best.zip",
        agent_eval=True,
    )["agent0"]["config"]
    assert (
        evaluating["eval_only"] is True
    ), "agent.eval must reach the SAC launcher like it reaches PPO."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_load_and_eval_compose_from_the_cli(setup: str) -> None:
    """The documented overrides land without a + prefix on both agents."""
    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=ppo",
                "agent.load_model=/runs/prev/model.zip",
                "agent.eval=true",
            ],
        )
    assert (
        str(cfg.agent.load_model) == "/runs/prev/model.zip"
    ), "agent.load_model must be a real config key."
    assert bool(cfg.agent.eval) is True, "agent.eval must be a real key."

    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=dreamer",
                "agent.load_model=/runs/prev/checkpoint.ckpt",
            ],
        )
    assert (
        str(cfg.agent.load_model) == "/runs/prev/checkpoint.ckpt"
    ), "Dreamer must accept a resume checkpoint from the CLI."

    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=sac",
                "agent.load_model=/runs/prev/model_best.zip",
                "agent.eval=true",
                "agent.buffer_size=5000",
            ],
        )
    assert (
        bool(cfg.agent.eval) is True
    ), "SAC must accept the same eval switch as PPO from the CLI."
    assert (
        int(cfg.agent.buffer_size) == 5000
    ), "agent.buffer_size must be a real SAC config key."


def test_wandb_flag_false_means_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FLOWGAMES_USE_WANDB=false disables the env's W&B attach.

    Without this, every killed diagnostic run orphans a W&B run that
    the dashboard reports as crashed.
    """
    monkeypatch.delenv("FLOWGAMES_USE_WANDB", raising=False)
    assert (
        wandb_enabled_from_env() is True
    ), "Unset keeps the environment's attach-by-default behavior."
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "false")
    assert (
        wandb_enabled_from_env() is False
    ), "An explicit false must disable W&B for the run."
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    assert wandb_enabled_from_env() is True, "An explicit true keeps W&B on."

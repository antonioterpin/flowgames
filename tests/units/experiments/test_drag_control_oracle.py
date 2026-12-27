"""Tests for the drag_control scripted-sine oracle agent.

The oracle drives an offset open-loop sine (``bias + amp * sin``) through
the same gymnasium wrapper the PPO agent trains against, so the reward
path can be calibrated with zero learning in the loop: one action per
complete observation delivery, the phase advancing at the env step rate
and restarting per episode, and a clean exit when the run's episode
budget is exhausted. drag_control's ``agent.sine`` section is validated
by the shared sine rule, its ``bias`` defaulting to 0.
"""

from __future__ import annotations

import math
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from experiments.drag_control.setup_v0.configs.agents import (
    build_agents_config,
)
from experiments.drag_control.setup_v0.configs.network import NETWORK_CONFIG
from experiments.drag_control.setup_v0.configs.oracle_agent import (
    build_oracle_agent_config,
)
from experiments.drag_control.setup_v0.process_configs import (
    build_process_configs as build_process_configs_v0,
)
from experiments.shared.agents.oracle import launch_oracle_agent
from experiments.shared.sine import SineSpec
from tests.support.fake_portal import FakePortalClient

_CLIENT = "flowgames.environment.wrappers.base_wrapper.portal.Client"

_FLOW_SHAPE = (16, 16, 2)
_AMP = 0.5
_BIAS = 0.25
_FREQ_HZ = 3.0
_STEPS = 5


def _feedback(**flags: Any) -> dict[str, Any]:
    """A complete v0 oracle observation delivery.

    Args:
        flags: Overrides merged over the default delivery fields.

    Returns:
        A FlowGamesFeedback dict for the scripted client.
    """
    feedback: dict[str, Any] = {
        "ready": True,
        "complete": True,
        "observation": {
            "torque.filtered": 0.0,
            "cylinder.speed": np.zeros(1, dtype=np.float32),
            "agent.previous_action": np.zeros(1, dtype=np.float32),
        },
        "reward": 0.25,
        "episode_done": False,
        "run_done": False,
    }
    feedback.update(flags)
    return feedback


@pytest.mark.parametrize("episodes", [1, 2])
def test_oracle_drives_the_sine_and_exits_at_run_end(
    monkeypatch: pytest.MonkeyPatch,
    episodes: int,
) -> None:
    """One offset-sine action per step, phase at the env rate, clean end."""
    config = build_oracle_agent_config(
        observations=frozenset({"torque.filtered"}),
        flow_shape=_FLOW_SHAPE,
        sine=SineSpec(amp=_AMP, bias=_BIAS, freq_hz=_FREQ_HZ),
    )
    # _STEPS steps, the last ending the episode; the reset after it finds
    # the run over.
    feedbacks = [_feedback() for _ in range(_STEPS)]
    feedbacks.append(_feedback(episode_done=True))
    run_over = {
        "ready": False,
        "observation": None,
        "reward": None,
        "episode_done": False,
        "run_done": True,
    }
    client = FakePortalClient(
        [_feedback(), *feedbacks] * episodes, exhausted_feedback=run_over
    )
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)

    launch_oracle_agent(
        config,
        build_agents_config(frozenset({"torque.filtered"})),
        NETWORK_CONFIG,
    )

    assert client.closed, "The oracle must close its env on the way out."
    steps_hz = float(config["steps_hz"])
    expected = [
        _BIAS + _AMP * math.sin(2.0 * math.pi * _FREQ_HZ * step / steps_hz)
        for step in range(_STEPS + 1)
    ] * episodes
    sent = [
        float(np.ravel(action["actions"]["cylinder.speed_command"])[0])
        for action in client.actions
    ]
    assert sent == pytest.approx(expected, abs=1e-6), (
        "The commanded sequence must be the offset sine sampled once per "
        "env step at the polling rate, restarting at phase zero each episode."
    )


def test_oracle_statistics_exclude_the_repeated_terminal_reward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only fresh rewards contribute to the episode mean and step count."""
    config = build_oracle_agent_config(
        observations=frozenset({"torque.filtered"}),
        flow_shape=_FLOW_SHAPE,
        sine=SineSpec(amp=_AMP, bias=_BIAS, freq_hz=_FREQ_HZ),
    )
    client = FakePortalClient(
        [
            _feedback(),
            _feedback(reward=2.0),
            _feedback(reward=6.0),
            _feedback(episode_done=True, ready=False),
        ],
        exhausted_feedback=_feedback(run_done=True, ready=False),
    )
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    logger = MagicMock()
    monkeypatch.setattr("experiments.shared.agents.oracle.logger", logger)

    launch_oracle_agent(
        config,
        build_agents_config(frozenset({"torque.filtered"})),
        NETWORK_CONFIG,
    )

    assert "mean per-step reward +2.7500 over 3 steps" in (
        logger.info.call_args_list[0].args[0]
    ), "Count the reset reward and exclude the repeated terminal reward"


def test_v0_process_configs_wire_the_oracle() -> None:
    """agent=oracle selects the oracle launcher and carries the sine."""
    configs = build_process_configs_v0(
        agent_type="oracle",
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=2,
        max_steps_per_episode=10,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
        oracle_sine={"amp": 1.0, "freq_hz": 3.0},
    )
    agent = configs["agent0"]
    assert (
        agent["launch_fn_name"] == "launch_oracle_agent"
    ), "The oracle type must dispatch to the oracle launcher."
    assert agent["config"]["sine"] == {
        "amp": 1.0,
        "bias": 0.0,
        "freq_hz": 3.0,
    }, "The sine reaches the agent config, its bias defaulting to 0."

    with pytest.raises(ValueError, match="oracle_sine"):
        build_process_configs_v0(
            agent_type="oracle",
            observations=frozenset({"torque.filtered"}),
            estimator="dis_jax",
            vision_overrides=None,
            max_episodes=2,
            max_steps_per_episode=10,
            model_save_path="/tmp/model",
            logdir="/tmp/logs",
        )


def test_v0_oracle_rejects_a_sine_out_of_the_action_range() -> None:
    """``|amp| + |bias| > 1`` would command past full speed."""
    with pytest.raises(ValueError, match=r"agent\.sine"):
        build_process_configs_v0(
            agent_type="oracle",
            observations=frozenset({"torque.filtered"}),
            estimator="dis_jax",
            vision_overrides=None,
            max_episodes=2,
            max_steps_per_episode=10,
            model_save_path="/tmp/model",
            logdir="/tmp/logs",
            oracle_sine={"amp": 0.8, "bias": 0.5, "freq_hz": 3.0},
        )


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_oracle_yaml_composes_with_the_documented_overrides(
    setup: str,
) -> None:
    """agent=oracle plus the protocol's sine overrides compose cleanly."""
    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=["agent=oracle", "agent.sine.freq_hz=1.0"],
        )
    assert (
        cfg.agent.type == "oracle"
    ), "The oracle agent group must select the oracle type."
    assert (
        float(cfg.agent.sine.freq_hz) == 1.0
    ), "The documented sine overrides must land without a + prefix."
    assert list(cfg.agent.observations) == [
        "torque",
        "motor_speed",
        "previous_action",
    ], "The oracle observes torque and cylinder feedback by default."

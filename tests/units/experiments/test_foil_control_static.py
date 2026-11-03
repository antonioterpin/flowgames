"""Pose reset, full-episode reward logging, and static-agent configuration."""

from __future__ import annotations

import math
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
    build_static_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.metrics import lift_to_drag
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.shared.agents.oracle import launch_oracle_agent
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import build_motor_layout
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap
from flowgames.actuation.sim.kstx06plus.actuator import shape_payload
from flowgames.sim_water_channel.foil_force import shape_forces
from tests.support.fake_portal import FakePortalClient

_CLIENT = "flowgames.environment.wrappers.base_wrapper.portal.Client"

_POSE = [5.0, 1.45, -5.0, -5.0, -2.32, 5.0, 5.0]

_RUN_OVER = {
    "ready": False,
    "observation": None,
    "reward": None,
    "episode_done": False,
    "run_done": True,
}

# How the environment ends an episode: no new observation or reward.
_EPISODE_OVER = {
    "ready": False,
    "observation": None,
    "reward": None,
    "episode_done": True,
    "run_done": False,
}


def _feedback(reward: float = 0.0, **flags: Any) -> dict[str, Any]:
    """A complete observation delivery for the foil's agent.

    Args:
        reward: The step's reward.
        flags: Overrides merged over the default delivery fields.

    Returns:
        A FlowGamesFeedback dict for the scripted client.
    """
    feedback: dict[str, Any] = {
        "ready": True,
        "complete": True,
        "observation": {
            Topics.FOIL_JOINT_ANGLES: np.zeros(7, dtype=np.float32),
            Topics.LOADCELL_FORCES: np.zeros(2, dtype=np.float32),
        },
        "reward": reward,
        "episode_done": False,
        "run_done": False,
    }
    feedback.update(flags)
    return feedback


def _episode(rewards: list[float]) -> list[dict[str, Any]]:
    """One episode's step deliveries, then the delivery that ends it."""
    return [*(_feedback(reward) for reward in rewards), _EPISODE_OVER]


def _run_static(
    monkeypatch: pytest.MonkeyPatch,
    episodes: list[list[float]],
    max_angle_deg: float | list[float] = 5.0,
    action_mapping: str = "independent",
) -> FakePortalClient:
    """Run the static agent through scripted episodes until the run is over.

    Each reset takes a delivery of its own; the reset after the last
    episode finds the run over.
    """
    feedbacks: list[dict[str, Any]] = []
    for rewards in episodes:
        feedbacks += [_feedback(12.0), *_episode(rewards)]
    client = FakePortalClient(feedbacks, exhausted_feedback=_RUN_OVER)
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    config = build_static_agent_config(
        obs_polling_freq=90.0,
        pose_deg=_POSE,
        foil_config={
            **load_shared_config("kstx06plus"),
            "max_angle_deg": max_angle_deg,
            "action_mapping": action_mapping,
        },
    )

    launch_oracle_agent(
        config, build_agents_config("lift_to_drag"), NETWORK_CONFIG
    )
    return client


def _composed(*overrides: str) -> dict[str, Any]:
    """The run's shipped config, composed and resolved to a plain dict."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


# --------------------------------------------------------------------- #
# The static agent itself
# --------------------------------------------------------------------- #
def test_the_static_agent_holds_its_pose_every_step_and_exits_at_run_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pose, as a fraction of 5 deg, on the foil's topic every step."""
    client = _run_static(monkeypatch, [[1.0, 2.0, 3.0], [4.0, 5.0]])

    assert client.closed, "The static agent must close its env on the way out"
    for agent, steps in client.reset_steps:
        assert (
            agent == Agents.AGENT_0
        ), "The static agent supplies its own reset pose"
        node, command = steps[0][0]
        assert node == Nodes.FOIL, "Reset targets the foil"
        assert command["command"] == "set_actuators", "Reset sends a pose"
        assert command["data"]["wait"], "Wait for joint arrival"
        assert command["data"]["values"] == pytest.approx(
            np.asarray(_POSE) / 5.0
        ), "Reset must move to the evaluation pose before measurement"
    assert (
        client.calls[0] == "prepare_episode"
    ), "Supply the pose before polling"
    sent = [action["actions"] for action in client.actions]
    assert len(sent) == 7, f"One action per step, 3+1 and 2+1, got {len(sent)}"
    for action in sent:
        assert list(action) == [
            Topics.FOIL_TARGET_ANGLES
        ], f"Only foil targets may be commanded, got {list(action)}"
        assert np.ravel(action[Topics.FOIL_TARGET_ANGLES]) == pytest.approx(
            [angle / 5.0 for angle in _POSE]
        ), f"The pose must be sent as a fraction of 5 deg, got {action}"


@pytest.mark.parametrize("limits", [10.0, [6.0, 7.0, 8.0, 9.0, 10.0, 6.0, 7.0]])
def test_static_actions_use_each_joints_configured_limit(
    monkeypatch: pytest.MonkeyPatch, limits: float | list[float]
) -> None:
    """Scalar and per-joint limits produce the requested geometric pose."""
    client = _run_static(monkeypatch, [[1.0]], max_angle_deg=limits)
    expected = np.asarray(_POSE) / np.asarray(limits)
    for action in (action["actions"] for action in client.actions):
        assert np.ravel(action[Topics.FOIL_TARGET_ANGLES]) == pytest.approx(
            expected
        ), "Scale every joint by its own actuator limit"


def test_each_episode_records_all_fresh_rewards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Count the initial observation and every subsequent measurement.

    The step that ends an episode brings no reward of its own (the wrapper
    repeats the last one), so it is not counted.
    """
    logger = MagicMock()
    monkeypatch.setattr("experiments.shared.agents.oracle.logger", logger)

    _run_static(monkeypatch, [[0.0, 0.0, 10.0, 20.0], [6.0, 6.0]])

    lines = [call.args[1] for call in logger.dictionary.call_args_list]
    assert lines == [
        {
            "episode": 0,
            "steps": 5,
            "mean_reward": 8.4,
        },
        {
            "episode": 1,
            "steps": 3,
            "mean_reward": 8.0,
        },
    ], f"Each episode must be summed up in order, got {lines}"


@pytest.mark.parametrize(
    "pose",
    [
        [0.0] * 6,
        [0.0] * 8,
        [5.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -5.5, 0.0, 0.0, 0.0],
        [math.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    ids=["six", "eight", "past-plus-5", "past-minus-5", "nan"],
)
def test_the_pose_must_be_7_angles_within_5_deg(pose: list[float]) -> None:
    """A pose the joints cannot take is refused when the run is built."""
    with pytest.raises(ValueError, match="pose_deg"):
        build_static_agent_config(
            pose_deg=pose,
            foil_config=load_shared_config("kstx06plus"),
            obs_polling_freq=90.0,
        )


def test_the_pose_may_reach_as_far_as_the_runs_joint_range() -> None:
    """7.5 deg is past a 5 deg range but within a 10 deg one."""
    pose = [7.5, 0.0, 0.0, 0.0, 0.0, 0.0, -10.0]

    config = build_static_agent_config(
        pose_deg=pose,
        foil_config={**load_shared_config("kstx06plus"), "max_angle_deg": 10.0},
        obs_polling_freq=90.0,
    )

    assert config["sine"]["bias"] == pytest.approx(
        np.asarray(pose) / 10.0
    ), f"A pose within 10 deg must be kept, got {config}"
    assert (
        config["reset_options"]["reset_steps"][0][0][1].data["values"]
        == config["sine"]["bias"]
    ), f"Reset must use the same normalized pose, got {config}"
    with pytest.raises(ValueError, match="pose_deg"):
        build_static_agent_config(
            pose_deg=pose,
            foil_config=load_shared_config("kstx06plus"),
            obs_polling_freq=90.0,
        )


# --------------------------------------------------------------------- #
# Its process and its preset
# --------------------------------------------------------------------- #
def test_the_static_agent_launches_through_its_registered_launcher() -> None:
    """agent=static dispatches to the shared sinusoidal controller."""
    config = build_static_agent_config(
        pose_deg=_POSE,
        foil_config=load_shared_config("kstx06plus"),
        obs_polling_freq=90.0,
    )

    process = build_process_configs(
        agent_type="static",
        agent_config=config,
        propellers=build_motor_layout(
            prop_ids=[19, 22],
            prop_speeds_rpm=[-300.0, 300.0],
            cylinder_ids=[],
            cylinder_max_rpm=0.0,
        ),
    )[Agents.AGENT_0]

    assert (
        process["launch_fn_name"] == "launch_oracle_agent"
    ), f"agent=static must launch the shared sinusoidal agent, got {process}"
    assert (
        launcher_fns["launch_oracle_agent"] is launch_oracle_agent
    ), "The shared sinusoidal agent's launcher must be registered"


def test_the_static_agent_preset_matches_its_reference_forces() -> None:
    """The configured reference pose retains its calibrated model result."""
    pytest.importorskip("neuralfoil")
    config = _composed("agent=static")

    forces = shape_forces(
        config["simulation"]["sim_params"],
        shape_payload(config["agent"]["pose_deg"]),
    )

    assert (
        config["agent"]["max_episodes"] == 2
    ), f"The static agent runs 2 episodes, got {config['agent']}"
    assert lift_to_drag(forces.lift_mn, forces.drag_mn) == pytest.approx(
        16.02, abs=0.05
    ), f"The reference pose should retain L/D 16.02, got {forces}"


def test_static_requires_a_pose_within_the_configured_clearance() -> None:
    """Reject a pose the actuator would scale instead of holding as given."""
    past = [9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0]
    foil = load_shared_config("kstx06plus", overrides={"max_angle_deg": 10.0})
    with pytest.raises(ValueError, match="pose_deg"):
        build_static_agent_config(
            pose_deg=past, foil_config=foil, obs_polling_freq=90.0
        )
    foil["wall_limit_mm"] = None
    config = build_static_agent_config(
        pose_deg=past, foil_config=foil, obs_polling_freq=90.0
    )
    assert config["sine"]["bias"] == pytest.approx(
        np.asarray(past) / 10.0
    ), "A disabled tip limit allows this pose"


def test_static_preserves_physical_pose_with_sequential_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The node mapping reaches the static agent through the config builder."""
    client = _run_static(
        monkeypatch, [[1.0]], max_angle_deg=10.0, action_mapping="sequential"
    )
    mapper = JointActionMap(
        [10.0] * 7, action_mapping="sequential", wall_limit_mm=25.0
    )
    for delivery in client.actions:
        action = np.ravel(delivery["actions"][Topics.FOIL_TARGET_ANGLES])
        np.testing.assert_allclose(mapper.decode(action), _POSE, atol=2e-6)


@pytest.mark.parametrize("static", [False, True])
def test_shared_sinusoidal_agent_supports_independent_joint_commands(
    monkeypatch: pytest.MonkeyPatch, static: bool
) -> None:
    """Run constant and oscillating vectors through the same controller."""
    config = build_static_agent_config(
        pose_deg=[0.0] * 7,
        obs_polling_freq=90.0,
        foil_config=load_shared_config("kstx06plus"),
    )
    biases = np.linspace(-0.3, 0.3, 7)
    amplitudes = np.zeros(7) if static else np.linspace(0.0, 0.2, 7)
    frequencies = np.arange(7, dtype=float) / 2.0
    config["sine"] = {
        "amp": amplitudes.tolist(),
        "bias": biases.tolist(),
        "freq_hz": frequencies.tolist(),
    }
    config["steps_hz"] = 8.0
    client = FakePortalClient(
        [_feedback(0.0), *_episode([0.0] * 4)] * 2,
        exhausted_feedback=_RUN_OVER,
    )
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    launch_oracle_agent(
        config, build_agents_config("lift_to_drag"), NETWORK_CONFIG
    )
    actions = [
        np.asarray(action["actions"][Topics.FOIL_TARGET_ANGLES])
        for action in client.actions
    ]
    expected = [
        biases + amplitudes * np.sin(2.0 * np.pi * frequencies * step / 8.0)
        for step in range(5)
    ] * 2
    np.testing.assert_allclose(actions, expected, atol=1e-7)
    assert (
        client.closed
    ), "The shared controller closes after the episode budget"

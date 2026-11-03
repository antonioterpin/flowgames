"""Tests for the foil experiment's pose oracle (foil_control, setup_v1).

The pose oracle holds one pose for every step of every episode, through
the unchanged environment, reset and reward, so the whole chain can be
checked against a known number with no learning in the loop. These tests
pin that it sends the pose, as a fraction of the joints' 5 deg, on the
foil's topic every step and leaves cleanly when the run is over; that it
sums each episode up, over all its steps and over its settled second half,
in a file; that its pose must be 7 angles within the joints' limits; that
it launches through its registered launcher; and that its preset holds the
offline optimum, which scores L/D 16.02 with NeuralFoil.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import goggles as gg
import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1 import optimum
from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
    build_pose_oracle_config,
)
from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Topics,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.pose_oracle import launch_pose_oracle
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import build_motor_layout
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


def _run_oracle(
    monkeypatch: pytest.MonkeyPatch,
    episodes: list[list[float]],
    max_angle_deg: float | list[float] = 5.0,
) -> FakePortalClient:
    """Run the oracle through scripted episodes until the run is over.

    Each reset takes a delivery of its own; the reset after the last
    episode finds the run over.
    """
    feedbacks: list[dict[str, Any]] = []
    for rewards in episodes:
        feedbacks += [_feedback(), *_episode(rewards)]
    client = FakePortalClient(feedbacks, exhausted_feedback=_RUN_OVER)
    monkeypatch.setattr(_CLIENT, lambda *args, **kwargs: client)
    config = build_pose_oracle_config(
        obs_polling_freq=90.0,
        pose_deg=_POSE,
        foil_config={
            **load_shared_config("kstx06plus"),
            "max_angle_deg": max_angle_deg,
        },
    )

    launch_pose_oracle(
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
# The oracle itself
# --------------------------------------------------------------------- #
def test_the_oracle_holds_its_pose_every_step_and_exits_at_run_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pose, as a fraction of 5 deg, on the foil's topic every step."""
    client = _run_oracle(monkeypatch, [[1.0, 2.0, 3.0], [4.0, 5.0]])

    assert client.closed, "The oracle must close its env on the way out"
    sent = [action["actions"] for action in client.actions]
    assert len(sent) == 7, f"One action per step, 3+1 and 2+1, got {len(sent)}"
    for action in sent:
        assert list(action) == [
            Topics.FOIL_TARGET_ANGLES
        ], f"The oracle commands the foil's targets only, got {list(action)}"
        assert np.ravel(action[Topics.FOIL_TARGET_ANGLES]) == pytest.approx(
            [angle / 5.0 for angle in _POSE]
        ), f"The pose must be sent as a fraction of 5 deg, got {action}"


@pytest.mark.parametrize("limits", [10.0, [6.0, 7.0, 8.0, 9.0, 10.0, 6.0, 7.0]])
def test_oracle_actions_use_each_joints_configured_limit(
    monkeypatch: pytest.MonkeyPatch, limits: float | list[float]
) -> None:
    """Scalar and per-joint limits produce the requested geometric pose."""
    client = _run_oracle(monkeypatch, [[1.0]], max_angle_deg=limits)
    expected = np.asarray(_POSE) / np.asarray(limits)
    for action in (action["actions"] for action in client.actions):
        assert np.ravel(action[Topics.FOIL_TARGET_ANGLES]) == pytest.approx(
            expected
        ), "Scale every joint by its own actuator limit"


def test_each_episode_is_summed_up_in_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Steps, the mean reward, and the mean over the settled second half.

    The step that ends an episode brings no reward of its own (the wrapper
    repeats the last one), so it is not counted.
    """
    gg.attach(
        gg.LocalStorageHandler(tmp_path, name=f"oracle:{tmp_path}"),
        scopes=["flowgames.experiments.foil_control.pose_oracle"],
    )
    try:
        _run_oracle(monkeypatch, [[0.0, 0.0, 10.0, 20.0], [6.0, 6.0]])
    finally:
        gg.finish()
    events = [
        json.loads(line)
        for line in (tmp_path / "log.jsonl").read_text().splitlines()
    ]
    lines = [
        event["payload"]
        for event in events
        if event.get("extra.name") == "oracle_episode"
    ]
    assert lines == [
        {
            "episode": 0,
            "steps": 4,
            "mean_reward": 7.5,
            "settled_mean_reward": 15.0,
        },
        {
            "episode": 1,
            "steps": 2,
            "mean_reward": 6.0,
            "settled_mean_reward": 6.0,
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
        build_pose_oracle_config(
            pose_deg=pose,
            foil_config=load_shared_config("kstx06plus"),
            obs_polling_freq=90.0,
        )


def test_the_pose_may_reach_as_far_as_the_runs_joint_range() -> None:
    """7.5 deg is past a 5 deg range but within a 10 deg one."""
    pose = [7.5, 0.0, 0.0, 0.0, 0.0, 0.0, -10.0]

    config = build_pose_oracle_config(
        pose_deg=pose,
        foil_config={**load_shared_config("kstx06plus"), "max_angle_deg": 10.0},
        obs_polling_freq=90.0,
    )

    assert (
        config["pose_deg"] == pose
    ), f"A pose within 10 deg must be kept, got {config}"
    assert (
        config["max_angle_deg"] == (10.0,) * 7
    ), f"The oracle must carry its range, got {config}"
    with pytest.raises(ValueError, match="pose_deg"):
        build_pose_oracle_config(
            pose_deg=pose,
            foil_config=load_shared_config("kstx06plus"),
            obs_polling_freq=90.0,
        )


# --------------------------------------------------------------------- #
# Its process and its preset
# --------------------------------------------------------------------- #
def test_the_oracle_launches_through_its_registered_launcher() -> None:
    """agent=oracle runs the pose oracle on the config it is given."""
    config = build_pose_oracle_config(
        pose_deg=_POSE,
        foil_config=load_shared_config("kstx06plus"),
        obs_polling_freq=90.0,
    )

    process = build_process_configs(
        agent_type="oracle",
        agent_config=config,
        propellers=build_motor_layout(
            prop_ids=[19, 22],
            prop_speeds_rpm=[-300.0, 300.0],
            cylinder_ids=[],
            cylinder_max_rpm=0.0,
        ),
    )[Agents.AGENT_0]

    assert (
        process["launch_fn_name"] == "launch_pose_oracle"
    ), f"agent=oracle must launch the pose oracle, got {process}"
    assert (
        launcher_fns["launch_pose_oracle"] is launch_pose_oracle
    ), "The pose oracle's launcher must be registered"


def test_the_oracle_preset_holds_the_offline_optimum() -> None:
    """Two episodes at F1's best pose: L/D 16.02 at the run's speed."""
    pytest.importorskip("neuralfoil")
    config = _composed("agent=oracle")
    speed = config["simulation"]["sim_params"]["water_speed_m_s"]

    pose = optimum.evaluate(
        optimum.law_settings(speed), config["agent"]["pose_deg"]
    )

    assert (
        config["agent"]["max_episodes"] == 2
    ), f"The oracle runs 2 episodes, got {config['agent']}"
    assert pose.lift_to_drag == pytest.approx(
        16.02, abs=0.05
    ), f"The preset must hold the optimum, L/D 16.02, got {pose}"


def test_oracle_requires_a_pose_within_the_configured_clearance() -> None:
    """Reject a pose the actuator would scale instead of holding as given."""
    past = [9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0]
    foil = load_shared_config("kstx06plus", overrides={"max_angle_deg": 10.0})
    with pytest.raises(ValueError, match="pose_deg"):
        build_pose_oracle_config(
            pose_deg=past, foil_config=foil, obs_polling_freq=90.0
        )
    foil["wall_limit_mm"] = None
    config = build_pose_oracle_config(
        pose_deg=past, foil_config=foil, obs_polling_freq=90.0
    )
    assert config["pose_deg"] == past, "A disabled tip limit allows this pose"

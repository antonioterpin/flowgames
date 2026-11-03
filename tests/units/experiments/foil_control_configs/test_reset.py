"""Foil reset configuration tests."""

from __future__ import annotations

import pytest

from experiments.foil_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.foil_control.setup_v1.metrics import force_reference_metrics
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
)

from .support import (
    _composed,
    _env_config,
)


def test_the_reset_brings_the_joints_home_holds_the_flow_then_settles() -> None:
    """Joints to 0 deg and propellers to their speeds; then a settle.

    The first reset comes only once every device is ready, the load cell's
    startup tare included, so the flow starts after the tare. Later resets
    send the same speeds, so the flow keeps running. The load cell is not
    tared again.
    """
    reset = _env_config(reset_settle_s=0.7)["reset_spec"]

    assert len(reset) == 2, f"The reset is two stages, got {reset}"
    commands = dict(reset[0])
    assert set(commands) == {
        Nodes.FOIL,
        Nodes.PROPELLERS,
    }, f"The first stage commands the foil and the propellers, got {commands}"
    home = commands[Nodes.FOIL]
    assert (home.command, home.data) == (
        "set_actuators",
        {
            "actuation_mode": "position",
            "values": [0.0] * len(FOIL_JOINT_NODES),
            "wait": True,
        },
    ), f"Every joint must go to 0 deg in position mode and land, got {home}"
    flow = commands[Nodes.PROPELLERS]
    assert (flow.command, flow.data) == (
        "set_actuators",
        {"actuation_mode": "speed", "values": [-1.0, 1.0], "wait": False},
    ), f"Each propeller must run at its full-scale speed, signed, got {flow}"
    ((node, settle),) = reset[1]
    assert (node, settle.command, settle.data) == (
        Nodes.ENV,
        "sleep",
        {"duration": 0.7},
    ), f"The environment must then wait reset_settle_s, got {settle}"


def test_a_reset_may_leave_the_joints_where_they_are() -> None:
    """Without reset_home, only the propellers' speeds; then the settle.

    The next episode then starts from the pose the last one left.
    """
    reset = _env_config(reset_home=False, reset_settle_s=0.0)["reset_spec"]

    assert len(reset) == 2, f"The reset is two stages, got {reset}"
    commands = dict(reset[0])
    assert set(commands) == {
        Nodes.PROPELLERS
    }, f"The first stage commands the propellers alone, got {commands}"
    ((node, settle),) = reset[1]
    assert (node, settle.command, settle.data) == (
        Nodes.ENV,
        "sleep",
        {"duration": 0.0},
    ), f"The environment then waits reset_settle_s, got {settle}"


def test_the_episode_settings_reach_the_environment() -> None:
    """The run's identity and length, as the environment reads them."""
    config = _env_config(max_episodes=4, max_steps_per_episode=123)

    expected = {
        "env_node_name": Nodes.ENV,
        "info_topic": Topics.INFO,
        "experiment": "foil_control",
        "training_run_name": "foil_test_run",
        "max_episodes": 4,
        "max_steps_per_episode": 123,
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


def test_default_episode_length_and_reset_settle() -> None:
    """Pin the default episode step budget and reset settling duration."""
    config = _composed()

    assert (
        config["max_steps_per_episode"] == 1800
    ), f"An episode is 1800 steps, got {config['max_steps_per_episode']}"
    assert (
        config["reset_settle_s"] == 60.0
    ), f"The reset settles for 60 s, got {config['reset_settle_s']}"


_REFERENCE = {"duration": 3.0}


def test_reference_collection_follows_the_full_neutral_settle() -> None:
    """Settle first, then collect the full timed baseline."""
    reset = _env_config(reset_settle_s=60.0, force_reference=_REFERENCE)[
        "reset_spec"
    ]
    assert len(reset) == 3, "Home and start flow, settle, then collect"
    assert reset[1][0][1].data == {
        "duration": 60.0
    }, "Preserve the full neutral settling period"
    node, collection = reset[2][0]
    assert (node, collection.command, collection.data["topic"]) == (
        Nodes.ENV,
        "data_collection",
        Topics.LOADCELL_FORCES,
    ), "Collect the neutral load-cell forces"
    assert collection.data["duration"] == 3.0, "Use the configured duration"
    assert (
        collection.data["fn"] is force_reference_metrics
    ), "Aggregate the collected force pairs"


@pytest.mark.parametrize(
    "duration", [-1, 0, True, "1", float("nan"), float("inf")]
)
def test_invalid_reference_settings_fail_before_launch(
    duration: object,
) -> None:
    """Reject invalid collection durations before starting devices."""
    with pytest.raises(ValueError, match="duration"):
        _env_config(force_reference={"duration": duration})


def test_reference_rejects_unrecognized_settings() -> None:
    """Obsolete stability settings cannot silently change the measurement."""
    with pytest.raises(
        ValueError, match="force_reference requires only a duration"
    ):
        _env_config(force_reference={"window_size": 30, "stable_after": 3.0})


def test_reference_defaults_collect_for_three_seconds() -> None:
    """The preset measures a three-second neutral baseline."""
    assert (
        _composed()["force_reference"] == _REFERENCE
    ), "Collect for three seconds after settling"


@pytest.mark.parametrize(
    "pose", [{"reset_foil_targets": [0.1] * 7}, {"reset_agent": "agent0"}]
)
@pytest.mark.parametrize("neutral_s", [0.0, 0.4])
def test_pose_reference_precedes_movement(pose: dict, neutral_s: float) -> None:
    """Collect even with zero neutral wait, before the selected pose."""
    reset = _env_config(
        **pose,
        reset_neutral_s=neutral_s,
        force_reference=_REFERENCE,
        reset_settle_s=0.5,
    )["reset_spec"]
    stages = [
        stage if isinstance(stage, dict) else stage[0][1].command
        for stage in reset[1:]
    ]
    expected = [
        "data_collection",
        {"from_agent": "agent0"} if "reset_agent" in pose else "set_actuators",
        "sleep",
    ]
    assert (
        stages == (["sleep"] if neutral_s else []) + expected
    ), "Measure neutral forces before moving to the selected pose"
    if neutral_s:
        assert reset[1][0][1].data == {
            "duration": neutral_s
        }, "Keep the full neutral wait"
    assert reset[-1][0][1].data == {
        "duration": 0.5
    }, "Keep the full pose settling duration"


def test_direct_candidate_reset_preserves_settling() -> None:
    """A search preserving its previous pose skips the neutral baseline."""
    reset = _env_config(
        reset_home=False,
        reset_agent="agent0",
        reset_neutral_s=0.4,
        force_reference=_REFERENCE,
        reset_settle_s=0.5,
    )["reset_spec"]
    assert [
        stage if isinstance(stage, dict) else stage[0][1].command
        for stage in reset
    ] == [
        "set_actuators",
        {"from_agent": "agent0"},
        "sleep",
    ], "Move directly to the candidate and settle"
    assert reset[-1][0][1].data == {
        "duration": 0.5
    }, "Keep the whole candidate settling period"

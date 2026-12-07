"""Foil reset configuration tests."""

from __future__ import annotations

import pytest

from experiments.foil_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.shared.data_collection import reference_metrics
from flowgames.actuation.kstx06plus.config import (
    FOIL_JOINT_NODES,
)

from .support import (
    _env_config,
)


def test_the_reset_brings_the_joints_home_holds_the_flow_then_settles() -> None:
    """Joints to 0 deg and propellers to their speeds; then a settle.

    The first reset comes only once every device is ready, the load cell's
    startup tare included, so the flow starts after the tare. Later resets
    send the same speeds, so the flow keeps running. Every reset waits for
    the propellers to report their speeds, so the settle never starts with a
    propeller that missed its command. The load cell is not tared again.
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
        {"actuation_mode": "speed", "values": [-1.0, 1.0], "wait": True},
    ), (
        "Each propeller must run at its full-scale speed, signed, and report "
        f"it before the settle, got {flow}"
    )
    ((node, settle),) = reset[1]
    assert (node, settle.command, settle.data) == (
        Nodes.ENV,
        "sleep",
        {"duration": 0.7},
    ), f"The environment must then wait reset_settle_s, got {settle}"


def test_a_reset_may_leave_the_joints_where_they_are() -> None:
    """Without reset_home, only the propellers' speeds; then the settle.

    The next episode then starts from the pose the last one left. The
    propellers still report their speeds before the settle.
    """
    reset = _env_config(reset_home=False, reset_settle_s=0.0)["reset_spec"]

    assert len(reset) == 2, f"The reset is two stages, got {reset}"
    commands = dict(reset[0])
    assert set(commands) == {
        Nodes.PROPELLERS
    }, f"The first stage commands the propellers alone, got {commands}"
    assert commands[Nodes.PROPELLERS].data[
        "wait"
    ], "A search also waits for the propellers' speeds"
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


_REFERENCE = {"topic": Topics.LOADCELL_FORCES, "duration": 3.0}


def test_reference_collection_follows_the_full_neutral_settle() -> None:
    """Settle first, then collect the full timed baseline."""
    reset = _env_config(reset_settle_s=60.0, reference=_REFERENCE)["reset_spec"]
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
        collection.data["fn"].func is reference_metrics
    ), "Use the shared baseline aggregation"
    assert collection.data["fn"].keywords == {
        "output_key": f"{Topics.LOADCELL_FORCES}_reference"
    }, "Name the baseline after its source topic"


@pytest.mark.parametrize(
    "duration", [-1, 0, True, "1", float("nan"), float("inf")]
)
def test_invalid_reference_settings_fail_before_launch(
    duration: object,
) -> None:
    """Reject invalid collection durations before starting devices."""
    with pytest.raises(ValueError, match="duration"):
        _env_config(reference={**_REFERENCE, "duration": duration})


def test_reference_rejects_unrecognized_settings() -> None:
    """Obsolete stability settings cannot silently change the measurement."""
    with pytest.raises(
        ValueError, match="reference requires a topic and duration"
    ):
        _env_config(reference={"window_size": 30, "stable_after": 3.0})


@pytest.mark.parametrize(
    "topic", ["ratio", "temperature", Topics.FOIL_JOINT_ANGLES]
)
def test_reference_collects_the_selected_topic(topic: str) -> None:
    """The reference is selected by topic, independently of physical units."""
    reset = _env_config(reference={**_REFERENCE, "topic": topic})["reset_spec"]
    command = reset[-1][0][1]
    assert command.data["topic"] == topic, "Subscribe to the configured topic"
    assert command.data["fn"]([0.25, 0.75]) == {
        f"{topic}_reference": 0.5
    }, "Use the common mean aggregation with a topic-derived result key"


@pytest.mark.parametrize("topic", [None, "", 3, False])
def test_reference_rejects_invalid_topics(topic: object) -> None:
    """Reject missing or non-string topic names before starting devices."""
    with pytest.raises(ValueError, match=r"reference\.topic"):
        _env_config(reference={**_REFERENCE, "topic": topic})


@pytest.mark.parametrize(
    "pose",
    [
        {"reset_foil_targets": [0.1] * len(FOIL_JOINT_NODES)},
        {"reset_agent": "agent0"},
    ],
)
@pytest.mark.parametrize("settle_s", [0.0, 0.4])
def test_every_pose_settles_with_reference_between_poses(
    pose: dict, settle_s: float
) -> None:
    """Neutral and selected poses share the same settling duration."""
    reset = _env_config(
        **pose,
        reference=_REFERENCE,
        reset_settle_s=settle_s,
    )["reset_spec"]
    stages = [
        stage if isinstance(stage, dict) else stage[0][1].command
        for stage in reset[1:]
    ]
    expected = [
        "sleep",
        "data_collection",
        {"from_agent": "agent0"} if "reset_agent" in pose else "set_actuators",
        "sleep",
    ]
    assert stages == expected, "Collect the reference between settled poses"
    for stage in (reset[1], reset[-1]):
        assert stage[0][1].data == {
            "duration": settle_s
        }, "Use the same settling duration for every pose"


def test_a_home_replay_pose_resets_like_a_learning_run() -> None:
    """A replay starting at home adds no second settle at the same pose.

    The neutral stage already brought the joints home and settled there, so
    the reset matches a learning run's: one settle, then the reference.
    """
    home = _env_config(
        reset_foil_targets=[0.0] * len(FOIL_JOINT_NODES),
        reference=_REFERENCE,
        reset_settle_s=0.4,
    )["reset_spec"]
    learning = _env_config(reference=_REFERENCE, reset_settle_s=0.4)[
        "reset_spec"
    ]
    assert [stage[0][1].command for stage in home] == [
        stage[0][1].command for stage in learning
    ], "Settle once at home, then collect the reference"


@pytest.mark.parametrize(
    "pose",
    [
        {"reset_foil_targets": [0.1] * len(FOIL_JOINT_NODES)},
        {"reset_agent": "agent0"},
    ],
)
@pytest.mark.parametrize("settle_s", [0.0, 0.5])
def test_direct_candidate_reset_preserves_settling(
    pose: dict, settle_s: float
) -> None:
    """A search preserving its previous pose skips the neutral baseline."""
    reset = _env_config(
        reset_home=False,
        **pose,
        reference=_REFERENCE,
        reset_settle_s=settle_s,
    )["reset_spec"]
    assert [
        stage if isinstance(stage, dict) else stage[0][1].command
        for stage in reset
    ] == [
        "set_actuators",
        {"from_agent": "agent0"} if "reset_agent" in pose else "set_actuators",
        "sleep",
    ], "Move directly to the candidate and settle"
    assert reset[-1][0][1].data == {
        "duration": settle_s
    }, "Keep the whole candidate settling period"

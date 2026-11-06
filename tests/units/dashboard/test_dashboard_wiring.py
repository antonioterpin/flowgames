"""Tests for the dashboard's env wiring (specs from the detected config).

``build_plan`` turns the (detection-adjusted) dashboard YAML into the same
ComponentSpec/AgentSpec values the demos run: one torque node per sensor,
one actuator node + one command agent per actuator, the camera node -- each
with the production launcher config -- plus the observer's obs spec and the
UI translation tables (native max, caps, topic-to-node badges).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from flowgames import settings
from flowgames.dashboard import wiring


@pytest.fixture
def sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the sim backend: the plan tests never touch hardware."""
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)


@pytest.fixture(params=[23.0, 41.0])
def config(tmp_path: Path, request: pytest.FixtureRequest) -> dict[str, Any]:
    """Exercise wiring with test-owned layouts and device settings."""
    rate = request.param
    devices = {
        "torque": {"measure_hz": 500},
        "myactuator": {
            "actuator_model": "MyActuator",
            "max_actuation_speed": 750,
        },
        "maxon": {"actuator_model": "Maxon", "max_actuation_speed": 200},
        "apisqueen": {"actuator_model": "Apisqueen", "n_actuators": 3},
        "camera": {"camera_config": {}},
        "estimator": {
            "config": {
                "postprocess": [
                    {
                        "name": "resize_flow",
                        "target_height": 12,
                        "target_width": 20,
                    }
                ]
            }
        },
    }
    for name, device_settings in devices.items():
        (tmp_path / f"{name}.yaml").write_text(json.dumps(device_settings))
    return {
        "pull_hz": 7,
        "torque": {
            "enabled": True,
            "sampling_hz": rate,
            "sensors": [
                {"name": f"torque_{i}", "config": str(tmp_path / "torque.yaml")}
                for i in (1, 2)
            ],
        },
        "actuators": [
            {
                "name": name,
                "enabled": True,
                "config": str(tmp_path / f"{name}.yaml"),
                "sampling_hz": rate,
                "motors": [{"id": i, "label": str(i)} for i in ids],
                **(
                    {"max_command": 0.25, "feedback": False}
                    if name == "apisqueen"
                    else {}
                ),
            }
            for name, ids in [
                ("myactuator", [1, 2, 3, 19, 20, 25, 26, 31]),
                ("maxon", [1]),
                ("apisqueen", [0, 1, 2]),
            ]
        ],
        "camera": {
            "enabled": True,
            "config": str(tmp_path / "camera.yaml"),
            "flow_estimator": str(tmp_path / "estimator.yaml"),
            "sampling_hz": rate,
            "sim_config": {"image_shape": [32, 48]},
        },
    }


def _component(plan: wiring.DashboardPlan, name: str) -> Any:
    return next(c for c in plan.components if c.name == name)


def test_sim_plan_includes_every_enabled_node(
    sim: None, config: dict[str, Any]
) -> None:
    """In sim nothing is probed: the env gets everything as configured."""
    plan = wiring.build_plan(config)
    assert [c.name for c in plan.components] == [
        "torque_1",
        "torque_2",
        "myactuator",
        "maxon",
        "apisqueen",
        "camera",
    ], "every enabled node must be in the env, in config order"
    assert plan.missing == {}, "sim must not report anything as missing"
    ports = [c.port for c in plan.components]
    assert len(set(ports)) == len(ports), "every node needs its own port"


def test_sim_plan_spawns_one_command_agent_per_actuator(
    sim: None, config: dict[str, Any]
) -> None:
    """Each actuator gets a dashboard-driven agent on its own command port."""
    plan = wiring.build_plan(config)
    assert [a.agent_id for a in plan.agents] == [
        "myactuator_agent",
        "maxon_agent",
        "apisqueen_agent",
    ], "one agent per actuator, in config order"
    command_ports = [a.config["command_port"] for a in plan.agents]
    assert len(set(command_ports)) == len(
        command_ports
    ), "each agent needs its own command RPC port"
    for spec in plan.agents:
        assert (
            spec.launch_fn_name == "launch_dashboard_agent"
        ), "the agents must use the dashboard launcher"
        assert spec.is_async, "command agents must never block each other"


def test_torque_node_config_matches_the_diagnostics_node(
    sim: None, config: dict[str, Any]
) -> None:
    """The torque node publishes and logs at the dashboard rate."""
    plan = wiring.build_plan(config)
    node = _component(plan, "torque_1")
    assert (
        node.launch_fn_name == "launch_torque_sensor"
    ), "the torque node runs the production launcher"
    assert (
        node.config["publish_torque"] is True
    ), "the torque node must publish its value"
    assert node.config["log_torque"] is True, (
        "logging must be on so the value and timing/<name>/dt_pub_torque_s "
        "reach goggles"
    )
    assert (
        node.config["sampling_hz"] == config["torque"]["sampling_hz"]
    ), "Use the explicitly configured publication rate"
    assert node.config["measure_hz"] == 500, (
        "the sim sensor reads at the device rate from the node config,"
        f" not one derived from the publish rate, got"
        f" {node.config['measure_hz']}"
    )
    assert "sim_config" in node.config, "sim needs a visible synthetic signal"
    assert node.observe_topics == [
        "/torque_1/value"
    ], "the env must observe the torque value"


def test_actuator_configs_follow_their_addressing_scheme(
    sim: None, config: dict[str, Any]
) -> None:
    """CAN/EPOS motors are keyed by id; the positional ESC counts motors."""
    plan = wiring.build_plan(config)
    for name in ("myactuator", "maxon", "apisqueen"):
        node = _component(plan, name)
        assert (
            node.config["sampling_hz"] == config["torque"]["sampling_hz"]
        ), f"{name} feedback loop must run at the shared configured rate"
    assert all(
        agent.config["command_hz"] == config["torque"]["sampling_hz"]
        for agent in plan.agents
    ), "every dashboard command agent must run at the shared configured rate"

    myactuator = _component(plan, "myactuator")
    assert myactuator.config["motor_ids"] == [
        1,
        2,
        3,
        19,
        20,
        25,
        26,
        31,
    ], "the CAN node is keyed by the detected motor ids"
    assert (
        myactuator.config["publish_feedback"] is True
    ), "feedback must stream for the overlay"
    assert (
        myactuator.config["log_feedback"] is True
    ), "feedback must be logged for the timing series"
    assert (
        myactuator.action_topic == "/myactuator/action"
    ), "the action topic follows the node name"
    assert myactuator.observe_topics == [
        "/myactuator/feedback"
    ], "the env must observe the feedback"

    apisqueen = _component(plan, "apisqueen")
    assert (
        apisqueen.config["n_actuators"] == 3
    ), "the positional ESC is sized by count, not motor ids"
    assert (
        apisqueen.config["publish_feedback"] is False
    ), "the ESC reports RPM against a throttle command: no overlay"
    assert apisqueen.data_topics == {}, "no feedback topic to declare"
    assert (
        apisqueen.action_topic == "/apisqueen/action"
    ), "the ESC still takes actions"


def test_caps_come_from_native_max_and_the_safety_ceiling(
    sim: None, config: dict[str, Any]
) -> None:
    """UI bounds are native units; agent caps are normalized by them."""
    plan = wiring.build_plan(config)
    # myactuator: 750 RPM native max, no extra cap -> full range.
    assert (
        plan.norm_max["myactuator"][1] == 750.0
    ), "the native max comes from the node config"
    assert (
        plan.cap_native["myactuator"][1] == 750.0
    ), "no max_command leaves the full range"
    # apisqueen: throttle max 1.0 capped at 0.25 by max_command.
    assert (
        plan.cap_native["apisqueen"][0] == 0.25
    ), "max_command lowers the native ceiling"
    agent = next(a for a in plan.agents if a.agent_id == "apisqueen_agent")
    assert agent.config["caps"] == {
        "0": 0.25,
        "1": 0.25,
        "2": 0.25,
    }, "the agent clamps in normalized units"


def test_camera_node_config_is_the_env_camera_convention(
    sim: None, config: dict[str, Any]
) -> None:
    """The camera runs the production launcher on the dashboard's configs."""
    plan = wiring.build_plan(config)
    camera = _component(plan, "camera")
    assert (
        camera.launch_fn_name == "launch_camera"
    ), "the camera runs the production launcher"
    assert camera.config["sampling_hz"] == {
        "image": config["camera"]["sampling_hz"],
        "flow": config["camera"]["sampling_hz"],
    }, "both streams use the configured rate"
    assert (
        camera.config["image_topic"] == "/camera/images"
    ), "the images topic follows the camera name"
    assert (
        camera.config["flow_topic"] == "/camera/flow"
    ), "the flow topic follows the camera name"
    # The requested estimator grid must reach the node.
    assert (camera.config["flow_height"], camera.config["flow_width"]) == (
        12,
        20,
    ), "the flow grid comes from the estimator config"
    sim_config = camera.config["camera_config"]["sim_config"]
    assert "initial_flow" in sim_config, "the sim camera needs a known flow"
    assert (
        sim_config["frame_rate"] == config["camera"]["sampling_hz"]
    ), "sim image-pair acquisition must run at the shared rate"
    assert (
        camera.config["preallocate"] is False
    ), "a diagnostics page must not grab the GPU"


def test_capture_period_reaches_the_camera_node(
    sim: None, config: dict[str, Any]
) -> None:
    """camera.log_full_s (the --log-full-s override) lands on the node."""
    config["camera"]["log_full_s"] = {"image": 2.0, "flow": 2.0}
    plan = wiring.build_plan(config)
    camera = _component(plan, "camera")
    assert camera.config["log_full_s"] == {
        "image": 2.0,
        "flow": 2.0,
    }, "the capture period must reach the node"


def test_observer_spec_covers_every_plotted_topic(
    sim: None, config: dict[str, Any]
) -> None:
    """The observer sees torque, feedback, actions, and the camera streams."""
    plan = wiring.build_plan(config)
    assert set(plan.obs_topics) == {
        "/torque_1/value",
        "/torque_2/value",
        "/myactuator/feedback",
        "/myactuator/action",
        "/maxon/feedback",
        "/maxon/action",
        "/apisqueen/action",
        "/camera/images",
        "/camera/flow",
    }, "every plotted topic must be observable"
    assert plan.pull_hz == pytest.approx(
        7.0
    ), "the in-process observer pulls at its own configured rate"


def test_badges_map_topics_to_ui_nodes(
    sim: None, config: dict[str, Any]
) -> None:
    """Rate badges: torque value, feedback (or command for the ESC), images."""
    plan = wiring.build_plan(config)
    assert (
        plan.topic_nodes["/torque_1/value"] == "torque_1"
    ), "the torque badge follows its value topic"
    assert (
        plan.topic_nodes["/myactuator/feedback"] == "myactuator"
    ), "the actuator badge follows its feedback"
    assert (
        plan.topic_nodes["/apisqueen/action"] == "apisqueen"
    ), "a feedback-less actuator shows its commanded rate"
    assert (
        plan.topic_nodes["/camera/images"] == "camera"
    ), "the camera badge follows the image stream"


def test_undetected_nodes_are_left_out_with_their_reason(
    sim: None, config: dict[str, Any]
) -> None:
    """A detect_note (or empty motor list) keeps the node out of the env."""
    config["actuators"][1]["motors"] = []
    config["actuators"][1]["detect_note"] = "no device detected"
    config["torque"]["sensors"][1]["detect_note"] = "no amplifier"
    plan = wiring.build_plan(config)
    names = [c.name for c in plan.components]
    assert "maxon" not in names, "an undetected actuator must be left out"
    assert "torque_2" not in names, "an undetected sensor must be left out"
    assert plan.missing == {
        "maxon": "no device detected",
        "torque_2": "no amplifier",
    }, "the reasons must surface for the UI strip"
    assert [a.agent_id for a in plan.agents] == [
        "myactuator_agent",
        "apisqueen_agent",
    ], "a missing actuator gets no command agent"


def test_disabled_sections_stay_out(sim: None, config: dict[str, Any]) -> None:
    """Disabled torque/camera sections produce no components at all."""
    config["torque"]["enabled"] = False
    config["camera"]["enabled"] = False
    for a in config["actuators"]:
        a["enabled"] = False
    plan = wiring.build_plan(config)
    assert plan.components == [], "nothing enabled, nothing wired"
    assert plan.agents == [], "no actuators, no agents"


@pytest.mark.parametrize(
    "dimensions",
    [
        {},
        {"rectified_width": 51, "rectified_height": 43},
    ],
)
def test_hardware_camera_uses_returned_image_dimensions(
    monkeypatch: pytest.MonkeyPatch, dimensions: dict[str, int]
) -> None:
    """Keep dashboard publication and default flow on the rectified grid."""
    camera_config = {
        "image_width": 80,
        "image_height": 60,
        "homography": [[1, 0, 0]],
        **dimensions,
    }
    monkeypatch.setattr(
        wiring,
        "load_node_config",
        lambda path: (
            {"camera_config": camera_config}
            if path == "camera.yaml"
            else {"config": {}}
        ),
    )
    config = wiring._camera_node_config(
        {
            "config": "camera.yaml",
            "flow_estimator": "estimator.yaml",
            "detect_port": True,
        },
        hardware=True,
        rate_hz=30,
    )
    expected = (51, 43) if dimensions.get("rectified_width") else (80, 60)
    assert (
        config["image_width"],
        config["image_height"],
    ) == expected, "Dashboard images must use the returned frame dimensions."
    assert (
        config["flow_width"],
        config["flow_height"],
    ) == expected, "The default flow grid must follow the returned image."

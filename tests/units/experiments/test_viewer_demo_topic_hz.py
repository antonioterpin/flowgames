"""Tests for the viewer demos' topic-rate stress wiring.

The topic-rate setting runs every publisher at the given rate (the acceptance
bar is that the viewer keeps rates true up to 100 Hz) and gives
the viewer pull rate the headroom the freshness protocol needs (at most
one sample per poll). The flow estimator stays as configured -- a
rate-stress run shows what it sustains -- unless ``--ground-truth-flow``
swaps in the sim camera's zero-latency known flow. In setup v1 the single
pipeline rate also paces the sine agent's command loop.
"""

from __future__ import annotations

import pytest

import experiments.viewer_demo.common.vision as vision_cfg
import experiments.viewer_demo.setup_v0.components as v0
import experiments.viewer_demo.setup_v1.components as v1
from experiments.viewer_demo.common import PULL_HEADROOM
from experiments.viewer_demo.common.assemble import (
    CLOCK_TOPIC,
    AgentSpec,
    _pace_on_clock,
)


@pytest.fixture
def sim_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the sim backend: rate-stress runs are sim-only.

    v1 has no backend branch of its own -- its rates come straight from
    ``configs/rates.yaml`` -- so only v0 and the shared vision config
    need pinning.
    """
    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(vision_cfg, "RUN_ON_HARDWARE", False)


def _configs_by_name(components: list) -> dict[str, dict]:
    """Map component name -> config for easy lookup."""
    return {comp.name: comp.config for comp in components}


def test_v0_config_defaults_every_publisher_and_agent_to_30_hz(
    sim_mode: None,
) -> None:
    """The shared config paces every v0 publisher and command agent."""
    rates = v0._component_rates(topic_hz=None)
    configs = _configs_by_name(v0.build_components(image_shape=(256, 256)))
    agents = v0.build_agents()

    assert set(rates.values()) == {
        30.0
    }, "every v0 publisher defaults to the configured 30 Hz rate"
    assert all(
        agent.config["command_hz"] == 30.0 for agent in agents
    ), "every v0 command loop defaults to the configured 30 Hz rate"
    assert (
        configs["torque"]["sampling_hz"] == rates["torque"]
    ), "the torque sensor publishes at its own configured rate"
    assert (
        configs["maxon"]["sampling_hz"] == rates["maxon"]
    ), "maxon feedback publishes at its own configured rate"
    assert configs["vision"]["sampling_hz"] == {
        "image": rates["image"],
        "flow": rates["flow"],
    }, "the publish rates are the configured values"
    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "the default flow estimator must stay the real one"


def test_sim_camera_rate_is_its_own_config_value(sim_mode: None) -> None:
    """The sim camera's acquisition rate comes straight from the config."""
    rates = v0._component_rates(topic_hz=None)
    configs = _configs_by_name(v0.build_components(image_shape=(256, 256)))

    assert (
        configs["vision"]["camera_config"]["sim_config"]["frame_rate"]
        == rates["image"]
    ), "the sim camera frame rate is the configured acquisition rate"


def test_build_components_topic_hz_sets_every_publisher(
    sim_mode: None,
) -> None:
    """--topic-hz drives torque, maxon, and both vision streams.

    The flow estimator stays as configured: a rate-stress run must show
    what the real estimator sustains at the requested demand.
    """
    configs = _configs_by_name(
        v0.build_components(image_shape=(256, 256), topic_hz=100.0)
    )
    agents = v0.build_agents(topic_hz=100.0)

    assert all(
        agent.config["command_hz"] == 100.0 for agent in agents
    ), "every agent must command at the requested rate"
    assert (
        configs["torque"]["sampling_hz"] == 100.0
    ), "torque must publish at the requested rate"
    assert (
        configs["torque"]["measure_hz"] >= 200.0
    ), "the sim sensor must sample faster than it publishes"
    assert (
        configs["maxon"]["sampling_hz"] == 100.0
    ), "maxon feedback must publish at the requested rate"
    assert configs["vision"]["sampling_hz"] == {
        "image": 100.0,
        "flow": 100.0,
    }, "both vision streams must publish at the requested rate"
    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "--topic-hz alone must keep the configured estimator"
    assert (
        configs["vision"]["camera_config"]["sim_config"]["frame_rate"] == 100.0
    ), "--topic-hz overrides the camera acquisition rate too"


def test_build_components_ground_truth_flow_swaps_the_estimator(
    sim_mode: None,
) -> None:
    """--ground-truth-flow selects the zero-latency sim estimator."""
    configs = _configs_by_name(
        v0.build_components(
            image_shape=(16, 16), topic_hz=100.0, ground_truth_flow=True
        )
    )

    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "ground_truth"
    ), "the flag must swap vision to the ground-truth estimator"
    assert (
        configs["vision"]["flow_height"],
        configs["vision"]["flow_width"],
    ) == (16, 16), "ground-truth flow must retain the requested output grid"


def test_build_viewer_config_default_follows_the_shared_rate() -> None:
    """Without --topic-hz the viewer derives its pull rate from YAML."""
    config = v0.build_viewer_config()
    assert config["pull_hz"] == pytest.approx(
        PULL_HEADROOM * 30.0
    ), "the default pull rate must be the YAML rate plus the headroom"


def test_build_viewer_config_scales_maxon_feedback_onto_the_axis() -> None:
    """The RPM feedback series lands on the panel's normalized axis.

    The Maxon reports feedback in RPM on both backends; the shipped yaml
    plots it against the normalized command, so the builder must inject
    the ``1 / max_rpm`` scale on the feedback series and leave every
    other series alone.
    """
    config = v0.build_viewer_config()
    feedback = [
        series
        for panel in config["panels"]
        for series in panel["series"]
        if series.get("topic") == v0.MAXON_FEEDBACK_TOPIC
    ]
    assert feedback, "the Maxon feedback series must be in the config"
    for series in feedback:
        assert series["scale"] == pytest.approx(1.0 / v0._MAXON_MAX_RPM), (
            "RPM feedback must be scaled onto the normalized axis, got"
            f" {series}"
        )


def test_build_viewer_config_topic_hz_raises_pull_rate() -> None:
    """--topic-hz gives the pull loop headroom over the publish rate.

    The env's freshness protocol delivers at most one fresh sample per
    poll, so the measured rate is capped by the pull rate: without
    headroom a 100 Hz topic would read as the pull rate, not 100 Hz.
    """
    config = v0.build_viewer_config(topic_hz=100.0)

    assert isinstance(config, dict), "a rate-stress run needs a dict config"
    assert (
        config["pull_hz"] == 160.0
    ), "pull_hz must be 1.6x the topic rate for freshness headroom"
    assert (
        config["port"] == 9925
    ), "the shipped viewer settings must carry over unchanged"


def test_rates_come_from_the_component_configs(sim_mode: None) -> None:
    """Each rate is the component's own, and --topic-hz moves them all.

    A component's rate belongs to the component, so hardware and
    simulation read it from the same file and a run paces itself the
    moment the component is instantiated.
    """
    rates = v0._component_rates(topic_hz=None)
    assert set(rates) == {
        "torque",
        "maxon",
        "myactuator",
        "image",
        "flow",
    }, f"every paced component must name a rate, got {sorted(rates)}"
    assert set(rates.values()) == {
        30.0
    }, f"the shipped component rates must agree, got {rates}"
    assert set(v0._component_rates(topic_hz=80.0).values()) == {
        80.0
    }, "--topic-hz must override every component rate, not just one"


def test_v1_rates_come_from_the_config_file(sim_mode: None) -> None:
    """Every v1 rate is the single pipeline rate in configs/rates.yaml.

    One value paces the sim camera, both vision streams, the MyActuator
    feedback, and the sine agent's command loop; nothing is derived in
    code.
    """
    rate = v1._component_rates(topic_hz=None)["myactuator"]
    assert rate == 30.0, "the v1 pipeline uses the shared configured default"
    configs = _configs_by_name(v1.build_components())
    (agent,) = v1.build_agents()

    assert configs["vision"]["sampling_hz"] == {
        "image": rate,
        "flow": rate,
    }, "both vision streams publish at the configured pipeline rate"
    assert (
        configs["myactuator"]["sampling_hz"] == rate
    ), "motor feedback publishes at the configured pipeline rate"
    assert (
        agent.config["command_hz"] == rate
    ), "the sine agent's command loop runs at the configured pipeline rate"


def test_v1_topic_hz_sets_every_publisher_and_the_agent(
    sim_mode: None,
) -> None:
    """--topic-hz drives the camera, both streams, feedback, and the agent.

    The flow estimator stays as configured: a rate-stress run must show
    what the real estimator sustains at the requested demand.
    """
    configs = _configs_by_name(v1.build_components(topic_hz=100.0))
    (agent,) = v1.build_agents(topic_hz=100.0)

    assert configs["vision"]["sampling_hz"] == {
        "image": 100.0,
        "flow": 100.0,
    }, "both vision streams must publish at the requested rate"
    assert (
        configs["vision"]["camera_config"]["sim_config"]["frame_rate"] == 100.0
    ), "--topic-hz paces the sim camera's pair generation too"
    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "--topic-hz alone must keep the configured estimator"
    assert (
        configs["myactuator"]["sampling_hz"] == 100.0
    ), "motor feedback must publish at the requested rate"
    assert (
        agent.config["command_hz"] == 100.0
    ), "the agent must command at the requested rate"


def test_rate_configuration_is_backend_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hardware and simulation load the same rates.

    A component's rate comes from the component's own config, so nothing
    about it depends on which backend reads that config.
    """
    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", False)
    sim_v0 = v0._component_rates(topic_hz=None)
    sim_v1 = v1._component_rates(topic_hz=None)["myactuator"]

    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", True)
    assert (
        v0._component_rates(topic_hz=None) == sim_v0
    ), "v0 must load the same defaults on hardware and in simulation"
    assert (
        v1._component_rates(topic_hz=None)["myactuator"] == sim_v1
    ), "v1 must load the same default on hardware and in simulation"
    assert set(sim_v0.values()) == {
        30.0
    }, f"every v0 default rate must be the shared 30 Hz, got {sim_v0}"
    assert sim_v1 == 30.0, f"the v1 default rate must be 30 Hz, got {sim_v1}"
    assert set(v0._component_rates(topic_hz=60.0).values()) == {
        60.0
    }, "--topic-hz must override every v0 rate"
    assert (
        v1._component_rates(topic_hz=60.0)["myactuator"] == 60.0
    ), "--topic-hz must override the v1 rate"


def test_v1_build_viewer_config_topic_hz_raises_pull_rate() -> None:
    """--topic-hz gives the v1 pull loop the same freshness headroom."""
    shipped = v1.build_viewer_config()
    config = v1.build_viewer_config(topic_hz=200.0)

    assert config["pull_hz"] == pytest.approx(
        PULL_HEADROOM * 200.0
    ), "pull_hz must gain the freshness headroom over the topic rate"
    assert (
        config["port"] == shipped["port"]
    ), "the shipped viewer settings must carry over unchanged"
    assert len(config["panels"]) == len(
        shipped["panels"]
    ), "the generated panels must be unaffected by the rate override"


def test_clock_paces_the_open_loop_agents_at_their_command_rate(
    sim_mode: None,
) -> None:
    """Both v0 sine agents step on ticks instead of free-running."""
    agents = v0.build_agents(topic_hz=100.0)

    clock = _pace_on_clock(agents)

    assert clock == {
        "topic": CLOCK_TOPIC,
        "tick_hz": 100.0,
    }, f"the clock must tick at the agents' command rate, got {clock}"
    for agent in agents:
        assert (
            agent.config["clock_topic"] == CLOCK_TOPIC
        ), f"agent {agent.agent_id} must be gated on the clock"
        assert agent.obs_spec == [
            CLOCK_TOPIC
        ], f"agent {agent.agent_id} must wait for a fresh tick to step"


def test_clock_leaves_the_asynchronous_viewer_free_running() -> None:
    """The viewer keeps pulling between ticks."""
    viewer = AgentSpec(
        agent_id="viewer", config={}, obs_spec=["/vision/images"], is_async=True
    )
    commanding = AgentSpec(
        agent_id="sine", config={"command_hz": 30.0}, obs_spec=[]
    )

    _pace_on_clock([commanding, viewer])

    assert (
        "clock_topic" not in viewer.config
    ), "an asynchronous agent must not be gated on the clock"
    assert viewer.obs_spec == [
        "/vision/images"
    ], "an asynchronous agent's obs spec must be left alone"


def test_clock_rejects_a_demo_with_no_command_rate_to_tick_at() -> None:
    """A tick rate has to come from an agent that declares one."""
    with pytest.raises(ValueError, match="positive command_hz"):
        _pace_on_clock([AgentSpec(agent_id="sine", config={}, obs_spec=[])])

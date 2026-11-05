"""Tests for the viewer demos' topic-rate stress wiring.

The topic-rate setting runs every publisher at the given rate (the acceptance
bar is that the viewer keeps rates true up to 100 Hz) and gives
the viewer pull rate the headroom the freshness protocol needs (at most
one sample per poll). The flow estimator stays as configured -- a
rate-stress run shows what it sustains -- unless the ground-truth edit
swaps in the sim camera's zero-latency known flow. In setup v1 the single
pipeline rate also paces the sine agent's command loop.
"""

from __future__ import annotations

from typing import Any

import pytest

import experiments.viewer_demo.setup_v0.components as v0
import experiments.viewer_demo.setup_v1.components as v1
from experiments.viewer_demo.shared import PULL_HEADROOM
from experiments.viewer_demo.shared.assemble import (
    CLOCK_TOPIC,
    AgentSpec,
    _pace_on_clock,
)
from experiments.viewer_demo.shared.component_rates import component_rates

_V0_RATE_COMPONENTS = {"torque": "torque_sensor", "maxon": "maxon"}
_V1_RATE_COMPONENTS = {"myactuator": "myactuator"}


def _cfg(**values: Any) -> dict[str, Any]:
    """A minimal demo config: the shared component files, unedited."""
    return dict(values)


def _configs_by_name(components: list) -> dict[str, dict]:
    """Map component name -> config for easy lookup."""
    return {comp.name: comp.config for comp in components}


def test_v0_config_defaults_every_publisher_and_agent_to_30_hz() -> None:
    """The shared config paces every v0 publisher and command agent."""
    rates = component_rates(None, _V0_RATE_COMPONENTS)
    configs = _configs_by_name(v0.build_components(_cfg()))
    agents = v0.build_agents(_cfg())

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


def test_sim_camera_acquisition_pacing_is_left_to_the_launcher() -> None:
    """No composed rate for the sim camera: the launcher defaults it.

    The camera launcher paces an unconfigured simulated camera at the image
    publish rate, so the pipeline stays sensor-paced without the experiment
    writing a second copy of the rate.
    """
    configs = _configs_by_name(v0.build_components(_cfg()))

    assert (
        "frame_rate" not in configs["vision"]["camera_config"]["sim_config"]
    ), "the composed config must not duplicate the image publish rate"


def test_build_components_topic_hz_sets_every_publisher() -> None:
    """topic_hz drives torque, maxon, and both vision streams.

    The flow estimator stays as configured: a rate-stress run must show
    what the real estimator sustains at the requested demand.
    """
    configs = _configs_by_name(v0.build_components(_cfg(topic_hz=100.0)))
    agents = v0.build_agents(_cfg(topic_hz=100.0))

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
    ), "topic_hz alone must keep the configured estimator"


def test_build_components_ground_truth_flow_swaps_the_estimator() -> None:
    """The ground-truth edit selects the zero-latency sim estimator."""
    configs = _configs_by_name(
        v0.build_components(_cfg(topic_hz=100.0, ground_truth_flow=True))
    )

    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "ground_truth"
    ), "the flag must swap vision to the ground-truth estimator"


def test_build_viewer_config_default_follows_the_shared_rate() -> None:
    """Without --topic-hz the viewer derives its pull rate from YAML."""
    config = v0.build_viewer_config(_cfg())
    assert config["pull_hz"] == pytest.approx(
        PULL_HEADROOM * 30.0
    ), "the default pull rate must be the YAML rate plus the headroom"


def test_build_viewer_config_scales_maxon_feedback_onto_the_axis() -> None:
    """The RPM feedback series lands on the panel's normalized axis.

    The Maxon reports feedback in RPM on both backends; the viewer yaml
    plots it against the normalized command, so the builder must inject
    the ``1 / max_rpm`` scale on the feedback series and leave every
    other series alone.
    """
    config = v0.build_viewer_config(_cfg(maxon={"max_actuation_speed": 500.0}))
    feedback = [
        series
        for panel in config["panels"]
        for series in panel["series"]
        if series.get("topic") == v0.MAXON_FEEDBACK_TOPIC
    ]
    assert feedback, "the Maxon feedback series must be in the config"
    for series in feedback:
        assert series["scale"] == pytest.approx(1.0 / 500.0), (
            "RPM feedback must be scaled onto the configured normalized "
            f"axis, got {series}"
        )


def test_build_viewer_config_topic_hz_raises_pull_rate() -> None:
    """--topic-hz gives the pull loop headroom over the publish rate.

    The env's freshness protocol delivers at most one fresh sample per
    poll, so the measured rate is capped by the pull rate: without
    headroom a 100 Hz topic would read as the pull rate, not 100 Hz.
    """
    config = v0.build_viewer_config(_cfg(topic_hz=100.0))

    assert isinstance(config, dict), "a rate-stress run needs a dict config"
    assert (
        config["pull_hz"] == 160.0
    ), "pull_hz must be 1.6x the topic rate for freshness headroom"
    assert (
        config["port"] == 9925
    ), "the shipped viewer settings must carry over unchanged"


def test_rates_come_from_the_component_configs() -> None:
    """Each rate is the component's own, and --topic-hz moves them all.

    A component's rate belongs to the component, so hardware and
    simulation read it from the same file and a run paces itself the
    moment the component is instantiated.
    """
    rates = component_rates(None, _V0_RATE_COMPONENTS)
    assert set(rates) == {
        "image",
        "flow",
        "torque",
        "maxon",
    }, f"only setup-v0's paced components may name rates, got {sorted(rates)}"
    assert set(rates.values()) == {
        30.0
    }, f"the shipped component rates must agree, got {rates}"
    assert set(component_rates(80.0, _V0_RATE_COMPONENTS).values()) == {
        80.0
    }, "--topic-hz must override every component rate, not just one"


def test_v1_rates_come_from_the_component_configs() -> None:
    """Every v1 rate comes from its shared component config.

    One value paces the sim camera, both vision streams, the MyActuator
    feedback, and the sine agent's command loop; nothing is derived in
    code.
    """
    rates = component_rates(None, _V1_RATE_COMPONENTS)
    assert set(rates) == {
        "image",
        "flow",
        "myactuator",
    }, f"only setup-v1's paced components may name rates, got {sorted(rates)}"
    rate = rates["myactuator"]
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


def test_v1_topic_hz_sets_every_publisher_and_the_agent() -> None:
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
        configs["vision"]["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "--topic-hz alone must keep the configured estimator"
    assert (
        configs["myactuator"]["sampling_hz"] == 100.0
    ), "motor feedback must publish at the requested rate"
    assert (
        agent.config["command_hz"] == 100.0
    ), "the agent must command at the requested rate"


def test_rate_configuration_is_shared_and_overridable() -> None:
    """Every default rate is the shared 30 Hz, and topic_hz moves them all.

    The rates come from the component configs alone; composition never
    reads the backend (see the composition-identity test in
    test_viewer_demo_scaling.py).
    """
    sim_v0 = component_rates(None, _V0_RATE_COMPONENTS)
    sim_v1 = component_rates(None, _V1_RATE_COMPONENTS)["myactuator"]

    assert set(sim_v0.values()) == {
        30.0
    }, f"every v0 default rate must be the shared 30 Hz, got {sim_v0}"
    assert sim_v1 == 30.0, f"the v1 default rate must be 30 Hz, got {sim_v1}"
    assert set(component_rates(60.0, _V0_RATE_COMPONENTS).values()) == {
        60.0
    }, "topic_hz must override every v0 rate"
    assert (
        component_rates(60.0, _V1_RATE_COMPONENTS)["myactuator"] == 60.0
    ), "topic_hz must override the v1 rate"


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


def test_clock_paces_the_open_loop_agents_at_their_command_rate() -> None:
    """Both v0 sine agents step on ticks instead of free-running."""
    agents = v0.build_agents(_cfg(topic_hz=100.0))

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
            {"topic": CLOCK_TOPIC, "include_age": False}
        ], f"agent {agent.agent_id} must wait for a fresh tick to step"


def test_clock_leaves_the_asynchronous_viewer_free_running() -> None:
    """The viewer keeps pulling between ticks."""
    viewer = AgentSpec(
        agent_id="viewer",
        config={},
        obs_spec=[{"topic": "/vision/images", "include_age": False}],
        is_async=True,
    )
    commanding = AgentSpec(
        agent_id="sine", config={"command_hz": 30.0}, obs_spec=[]
    )

    _pace_on_clock([commanding, viewer])

    assert (
        "clock_topic" not in viewer.config
    ), "an asynchronous agent must not be gated on the clock"
    assert viewer.obs_spec == [
        {"topic": "/vision/images", "include_age": False}
    ], "an asynchronous agent's obs spec must be left alone"


def test_clock_rejects_a_demo_with_no_command_rate_to_tick_at() -> None:
    """A tick rate has to come from an agent that declares one."""
    with pytest.raises(ValueError, match="positive command_hz"):
        _pace_on_clock([AgentSpec(agent_id="sine", config={}, obs_spec=[])])

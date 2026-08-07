"""Tests for the viewer demo's --topic-hz rate-stress wiring, both setups.

``--topic-hz`` runs every publisher at the given rate (the acceptance
bar is that the viewer keeps rates true up to 100 Hz) and gives
the viewer pull rate the headroom the freshness protocol needs (at most
one sample per poll). The flow estimator stays as configured -- a
rate-stress run shows what it sustains -- unless ``--ground-truth-flow``
swaps in the sim camera's zero-latency known flow. In setup v1 the single
pipeline rate also paces the sine agent's command loop.
"""

from __future__ import annotations

import goggles as gg
import pytest

import experiments.viewer_demo.common.vision as vision_cfg
import experiments.viewer_demo.setup_v0.components as v0
import experiments.viewer_demo.setup_v1.components as v1
from experiments.viewer_demo.common import PULL_HEADROOM


@pytest.fixture
def sim_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the sim backend: rate-stress runs are sim-only."""
    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(v1, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(vision_cfg, "RUN_ON_HARDWARE", False)
    # Ambient hygiene: the machine's sim-rate knob must not skew the tests.
    monkeypatch.delenv("FLOWGAMES_SIM_HZ", raising=False)


def _configs_by_name(components: list) -> dict[str, dict]:
    """Map component name -> config for easy lookup."""
    return {comp.name: comp.config for comp in components}


def test_v0_sim_defaults_every_publisher_and_agent_to_100_hz(
    sim_mode: None,
) -> None:
    """The shared sim demand paces every v0 publisher and command agent."""
    rates = v0._load_rates(topic_hz=None)
    configs = _configs_by_name(v0.build_components())
    agents = v0.build_agents()

    assert set(rates.values()) == {100.0}, (
        "every v0 sim publisher defaults to the protocol's 100 Hz rate"
    )
    assert all(agent.config["rate_hz"] == 100.0 for agent in agents), (
        "every v0 sim command loop defaults to 100 Hz"
    )
    assert (
        configs["torque"]["sampling_hz"] == rates["torque_hz"]
    ), "the torque sensor publishes at its own configured rate"
    assert (
        configs["maxon"]["sampling_hz"] == rates["maxon_feedback_hz"]
    ), "maxon feedback publishes at its own configured rate"
    assert configs["vision"]["sampling_hz"] == {
        "image": rates["image_hz"],
        "flow": rates["flow_hz"],
    }, "the publish rates are the configured values"
    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "the default flow estimator must stay the real one"


def test_sim_camera_rate_is_its_own_config_value(sim_mode: None) -> None:
    """The sim camera's acquisition rate comes straight from the config."""
    rates = v0._load_rates(topic_hz=None)
    configs = _configs_by_name(v0.build_components())

    assert (
        configs["vision"]["camera_config"]["sim_config"]["frame_rate"]
        == rates["camera_pair_hz"]
    ), "the sim camera frame rate is the configured acquisition rate"


def test_build_components_topic_hz_sets_every_publisher(
    sim_mode: None,
) -> None:
    """--topic-hz drives torque, maxon, and both vision streams.

    The flow estimator stays as configured: a rate-stress run must show
    what the real estimator sustains at the requested demand.
    """
    configs = _configs_by_name(v0.build_components(topic_hz=100.0))
    agents = v0.build_agents(topic_hz=100.0)

    assert all(agent.config["rate_hz"] == 100.0 for agent in agents)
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
        v0.build_components(topic_hz=100.0, ground_truth_flow=True)
    )

    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "ground_truth"
    ), "the flag must swap vision to the ground-truth estimator"


def test_build_viewer_config_default_keeps_the_shipped_rates() -> None:
    """Without --topic-hz the viewer runs at the shipped yaml's rates."""
    shipped = dict(gg.load_configuration(v0.viewer_config_path()))
    config = v0.build_viewer_config()
    assert config.get("pull_hz") == shipped.get("pull_hz"), (
        "the default viewer config must keep the shipped pull rate, got"
        f" {config.get('pull_hz')}"
    )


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


def test_v1_rates_come_from_the_config_file(sim_mode: None) -> None:
    """Every v1 rate is the single pipeline rate in configs/rates.yaml.

    One value paces the sim camera, both vision streams, the MyActuator
    feedback, and the sine agent's command loop; nothing is derived in
    code.
    """
    rate = v1._load_rate(topic_hz=None)
    assert rate == 100.0, "the v1 sim pipeline defaults to 100 Hz"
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
        agent.config["rate_hz"] == rate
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
        agent.config["rate_hz"] == 100.0
    ), "the agent must command at the requested rate"


def test_v0_sim_rate_env_var_tunes_sim_and_loses_to_topic_hz(
    sim_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FLOWGAMES_SIM_HZ tunes every v0 sim loop; the CLI override wins."""
    monkeypatch.setenv("FLOWGAMES_SIM_HZ", "60")

    assert set(v0._load_rates(topic_hz=None).values()) == {60.0}
    assert set(v0._load_rates(topic_hz=100.0).values()) == {100.0}


def test_v0_hardware_keeps_its_configured_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared sim default and env knob never alter v0 hardware rates."""
    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", True)
    monkeypatch.setenv("FLOWGAMES_SIM_HZ", "60")

    assert set(v0._load_rates(topic_hz=None).values()) != {60.0}
    assert set(v0._load_rates(topic_hz=None).values()) != {100.0}


def test_v1_sim_rate_env_var_tunes_sim_and_loses_to_topic_hz(
    sim_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FLOWGAMES_SIM_HZ tunes the sim pipeline; the CLI override wins."""
    monkeypatch.setenv("FLOWGAMES_SIM_HZ", "60")

    assert (
        v1._load_rate(topic_hz=None) == 60.0
    ), "the env var must tune the sim pipeline rate"
    assert (
        v1._load_rate(topic_hz=100.0) == 100.0
    ), "--topic-hz must win over the env var"


def test_v1_hardware_ignores_the_sim_rate_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On hardware the pipeline rate is the configured value, full stop."""
    monkeypatch.setattr(v1, "RUN_ON_HARDWARE", True)
    monkeypatch.delenv("FLOWGAMES_SIM_HZ", raising=False)
    configured = v1._load_rate(topic_hz=None)
    monkeypatch.setenv("FLOWGAMES_SIM_HZ", "60")

    assert (
        v1._load_rate(topic_hz=None) == configured
    ), "hardware must keep the configured rate despite the sim env var"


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

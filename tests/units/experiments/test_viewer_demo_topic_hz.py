"""Tests for the viewer demo's --topic-hz rate-stress wiring.

``--topic-hz`` runs every publisher at the given rate (issue #107's
acceptance bar is that the viewer keeps rates true up to 100 Hz) and gives
the viewer pull rate the headroom the freshness protocol needs (at most
one sample per poll). The flow estimator stays as configured -- a
rate-stress run shows what it sustains -- unless ``--ground-truth-flow``
swaps in the sim camera's zero-latency known flow.
"""

from __future__ import annotations

import pytest

import experiments.viewer_demo.common.vision as vision_cfg
import experiments.viewer_demo.setup_v0.components as v0


@pytest.fixture
def sim_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the sim backend: rate-stress runs are sim-only."""
    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(vision_cfg, "RUN_ON_HARDWARE", False)


@pytest.fixture
def hw_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the hardware backend."""
    monkeypatch.setattr(v0, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(vision_cfg, "RUN_ON_HARDWARE", True)


def _configs_by_name(components: list) -> dict[str, dict]:
    """Map component name -> config for easy lookup."""
    return {comp.name: comp.config for comp in components}


def test_build_components_sim_vision_follows_actuation(sim_mode: None) -> None:
    """In sim the synthetic camera runs at the actuation rate.

    Flow is one field per image pair (frames at twice the flow rate); the
    sim camera has no acquisition limit, so the demo delivers flow at the
    actuation frequency instead of lagging at half rate.
    """
    configs = _configs_by_name(v0.build_components())

    assert (
        configs["torque"]["sampling_hz"] == v0._ACTUATION_HZ
    ), "the torque rate must follow the actuation rate"
    assert (
        configs["maxon"]["sampling_hz"] == v0._ACTUATION_HZ
    ), "the maxon rate must follow the actuation rate"
    assert configs["vision"]["sampling_hz"] == {
        "image": v0._ACTUATION_HZ,
        "flow": v0._ACTUATION_HZ,
    }, "the sim camera must follow the actuation rate"
    assert (
        configs["vision"]["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "the default flow estimator must stay the real one"


def test_build_components_hw_vision_follows_the_camera(hw_mode: None) -> None:
    """On hardware vision is paced by the camera, not the actuation rate.

    The acquisition frequency is a property of the PIV camera + laser;
    actuation and vision rates are deliberately independent there.
    """
    configs = _configs_by_name(v0.build_components())

    assert (
        configs["torque"]["sampling_hz"] == v0._ACTUATION_HZ
    ), "actuation-side rates are unchanged on hardware"
    assert configs["vision"]["sampling_hz"] == {
        "image": v0._HW_CAMERA_PAIR_HZ,
        "flow": v0._HW_CAMERA_PAIR_HZ,
    }, "hardware vision must keep the camera's acquisition rate"


def test_build_components_topic_hz_sets_every_publisher(
    sim_mode: None,
) -> None:
    """--topic-hz drives torque, maxon, and both vision streams.

    The flow estimator stays as configured: a rate-stress run must show
    what the real estimator sustains at the requested demand.
    """
    configs = _configs_by_name(v0.build_components(topic_hz=100.0))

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


def test_build_viewer_config_default_is_the_shipped_path() -> None:
    """Without --topic-hz the viewer runs off the shipped yaml."""
    assert (
        v0.build_viewer_config() == v0.viewer_config_path()
    ), "the default viewer config must be the shipped yaml path"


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

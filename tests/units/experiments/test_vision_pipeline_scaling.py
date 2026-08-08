"""Configuration tests for vision-pipeline scaling setup-v0."""

from __future__ import annotations

from typing import Any

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.shared.agents import launch_sine_agent
from experiments.vision_pipeline_scaling.common.run_one import training_run_name
from experiments.vision_pipeline_scaling.setup_v0 import build_config
from experiments.vision_pipeline_scaling.setup_v0.build_config import (
    TeamSpec,
    build_base_configs,
    build_viewer_config,
    build_vision_config,
    teams_from_config,
)
from experiments.vision_pipeline_scaling.setup_v0.configs.agents import (
    team_agent_id,
)
from experiments.vision_pipeline_scaling.setup_v0.configs.network import (
    Nodes,
    Topics,
)
from flowgames.rates import pull_hz_for


@pytest.fixture(autouse=True)
def _simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force setup assembly down the simulation branch."""
    monkeypatch.setattr(build_config, "RUN_ON_HARDWARE", False)


def _config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "image_shape": 256,
        "vision_gpu": 0,
        "topic_hz": 30.0,
        "vision_mode": "images_flow",
        "viewer_port": 9925,
        "log_full_s": 1.0,
    }
    config.update(overrides)
    return config


def _teams() -> list[TeamSpec]:
    return teams_from_config(
        {
            "prop": {"sine": {"amp": 0.025, "bias": 0.23, "freq_hz": 1.0}},
            "motor": {
                "sine": {"amp": 1.0, "bias": 0.0, "freq_hz": 3.0},
                "max_actuation_speed": 150.0,
            },
        }
    )


@pytest.mark.parametrize(
    ("mode", "expected_topics"),
    [
        ("images", [Topics.IMAGES]),
        ("flow", [Topics.FLOW]),
        ("images_flow", [Topics.IMAGES, Topics.FLOW]),
    ],
)
def test_modes_select_publication_logging_and_viewer_streams(
    mode: str, expected_topics: list[str]
) -> None:
    """Each mode consistently selects its image and flow output paths."""
    config = _config(vision_mode=mode)
    vision = build_vision_config(config)
    viewer = build_viewer_config(config, _teams())

    assert [
        stream["topic"] for stream in viewer["streams"]
    ] == expected_topics, "Viewer streams must match the selected vision mode."
    assert vision["publish"]["image"] == (
        Topics.IMAGES in expected_topics
    ), "Image publication must match the selected vision mode."
    assert vision["publish"]["flow"] == (
        Topics.FLOW in expected_topics
    ), "Flow publication must match the selected vision mode."
    assert vision["log_full_s"]["image"] == (
        1.0 if Topics.IMAGES in expected_topics else None
    ), "Full image logging must match the selected vision mode."
    assert vision["log_full_s"]["flow"] == (
        1.0 if Topics.FLOW in expected_topics else None
    ), "Full flow logging must match the selected vision mode."
    _, _, _, obs_specs = build_base_configs(config, _teams())
    assert obs_specs == {
        team_agent_id("motor"): expected_topics,
        team_agent_id("prop"): expected_topics,
    }, "Both agents must observe the selected vision topics."


def test_shape_and_rate_reach_camera_estimator_and_publication() -> None:
    """Payload scaling preserves the fixed flow-preprocessing resolution."""
    vision = build_vision_config(_config(image_shape=1024, topic_hz=100.0))

    assert vision["sampling_hz"] == {
        "image": 100.0,
        "flow": 100.0,
    }, "Image and flow publication must use topic_hz."
    assert vision["camera_config"]["sim_config"]["image_shape"] == [
        1024,
        1024,
    ], "SynthPix must receive the selected image shape."
    assert (
        vision["camera_config"]["sim_config"]["frame_rate"] == 100.0
    ), "SynthPix must use topic_hz."
    assert (vision["image_height"], vision["image_width"]) == (
        1024,
        1024,
    ), "Published images must use the selected shape."
    assert (vision["flow_height"], vision["flow_width"]) == (
        1024,
        1024,
    ), "Published flow must use the selected shape."
    estimator = vision["ff_estimator_config"]["config"]
    assert (
        estimator["preprocess"][0]["target_height"] == 256
    ), "Flow preprocessing height must remain fixed at 256."
    assert (
        estimator["preprocess"][0]["target_width"] == 256
    ), "Flow preprocessing width must remain fixed at 256."
    assert (
        estimator["postprocess"][0]["target_height"] == 1024
    ), "Flow output height must use the selected shape."
    assert (
        estimator["postprocess"][0]["target_width"] == 1024
    ), "Flow output width must use the selected shape."


def test_vision_gpu_reaches_vision_component() -> None:
    """The Hydra vision GPU selection reaches the component configuration."""
    vision = build_vision_config(_config(vision_gpu=1))

    assert vision["gpu"] == 1, "The vision component must use vision_gpu."


@pytest.mark.parametrize(
    ("topic_hz", "expected_hz"), [(30.0, "30"), (30.5, "30.5")]
)
def test_training_run_name_contains_scaling_axes(
    topic_hz: float, expected_hz: str
) -> None:
    """Run names identify shape, cleanly formatted rate, and vision mode."""
    name = training_run_name(
        "vision_scaling_v0",
        "20260808_120000",
        _config(topic_hz=topic_hz),
    )

    assert name == (
        f"vision_scaling_v0_shape256_hz{expected_hz}_images_flow_"
        "20260808_120000"
    ), "The run name must contain all scaling axes and retain its timestamp."


def test_topic_hz_drives_components_and_preserves_sine_configuration() -> None:
    """One rate drives the stack without changing the sine action law."""
    teams = _teams()
    process_configs, env_config, launcher_fns, _ = build_base_configs(
        _config(topic_hz=100.0), teams
    )

    assert (
        launcher_fns["launch_sine_agent"] is launch_sine_agent
    ), "The experiment must retain the shared sine-agent launcher."
    assert (
        "launch_vision_agent" not in launcher_fns
    ), "No custom vision-agent launcher should be registered."
    assert (
        "vision_controller" not in process_configs
    ), "No custom vision-controller process should be configured."
    for team_name in ("motor", "prop"):
        agent = process_configs[team_agent_id(team_name)]
        assert (
            agent["launch_fn_name"] == "launch_sine_agent"
        ), f"{team_name} must use the sine-agent launcher."
        assert (
            agent["config"]["command_hz"] == 100.0
        ), f"{team_name} command cadence must use topic_hz."
        assert (
            "clock_topic" not in agent["config"]
        ), f"{team_name} must remain wall-clock paced."
        team = next(team for team in teams if team.name == team_name)
        assert (
            agent["config"]["amp"] == team.sine.amp
        ), f"{team_name} sine amplitude must be preserved."
        assert (
            agent["config"]["bias"] == team.sine.bias
        ), f"{team_name} sine bias must be preserved."
        assert (
            agent["config"]["freq_hz"] == team.sine.freq_hz
        ), f"{team_name} sine frequency must be preserved."
    assert "clock" not in env_config, "The experiment must not add a clock."
    assert (
        process_configs[Nodes.PROP]["config"]["sampling_hz"] == 100.0
    ), "Propeller feedback cadence must use topic_hz."
    assert (
        process_configs[Nodes.MOTOR]["config"]["sampling_hz"] == 100.0
    ), "Motor feedback cadence must use topic_hz."
    assert (
        process_configs[Nodes.TORQUE]["config"]["sampling_hz"] == 100.0
    ), "Torque publication cadence must use topic_hz."
    assert (
        process_configs[Nodes.VISION]["config"]["sampling_hz"]["image"] == 100.0
    ), "Image publication cadence must use topic_hz."
    assert (
        process_configs[Nodes.VISION]["config"]["sampling_hz"]["flow"] == 100.0
    ), "Flow publication cadence must use topic_hz."
    assert build_viewer_config(_config(topic_hz=100.0), teams)[
        "pull_hz"
    ] == pull_hz_for(100.0), "Viewer pull cadence must derive from topic_hz."


def test_non_positive_topic_hz_is_rejected() -> None:
    """The global topic rate must be positive."""
    with pytest.raises(ValueError, match="topic_hz must be positive"):
        build_base_configs(_config(topic_hz=0.0), _teams())


def test_hydra_config_exposes_teams_and_scaling_axes() -> None:
    """The public CLI axes compose with the fixed sine-team preset."""
    with initialize_config_module(
        config_module="experiments.vision_pipeline_scaling.setup_v0.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "image_shape=16",
                "vision_gpu=1",
                "topic_hz=10",
                "vision_mode=flow",
                "n_episodes=1",
                "max_steps_per_episode=5",
            ],
        )
    resolved = OmegaConf.to_container(cfg, resolve=True)

    assert isinstance(resolved, dict), "Hydra must compose a mapping."
    assert set(resolved["teams"]) == {
        "motor",
        "prop",
    }, "Hydra must compose both fixed-policy teams."
    assert resolved["image_shape"] == 16, "Hydra must apply image_shape."
    assert resolved["vision_gpu"] == 1, "Hydra must apply vision_gpu."
    assert resolved["topic_hz"] == 10, "Hydra must apply topic_hz."
    assert "vision_hz" not in resolved, "The legacy vision_hz key must be gone."
    assert (
        "control_hz" not in resolved
    ), "The legacy control_hz key must be gone."
    assert (
        "component_hz" not in resolved
    ), "The legacy component_hz key must be gone."
    assert resolved["vision_mode"] == "flow", "Hydra must apply vision_mode."
    assert resolved["n_episodes"] == 1, "Hydra must apply n_episodes."
    assert (
        resolved["max_steps_per_episode"] == 5
    ), "Hydra must apply max_steps_per_episode."

"""Hydra and vision-composition tests for viewer-demo setup-v0."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.viewer_demo.setup_v0 import components
from experiments.viewer_demo.shared.assemble import _add_viewer_agent
from experiments.viewer_demo.shared.vision import load_piv_camera_config
from flowgames import settings
from flowgames.viewer.app import _build_layout, build_stream_config

dispatcher = importlib.import_module("experiments.viewer_demo.setup_v0.run")
run_one_module = importlib.import_module(
    "experiments.viewer_demo.setup_v0.run_one"
)


def _demo_config(*overrides: str) -> dict[str, Any]:
    """The demo's shipped Hydra config, resolved with the given overrides."""
    with initialize_config_module(
        config_module="experiments.viewer_demo.setup_v0.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict), "the demo config must be a mapping"
    return cast(dict[str, Any], resolved)


def _vision(config: dict[str, Any]) -> dict[str, Any]:
    """The vision node's config out of the built component specs."""
    return next(
        item.config
        for item in components.build_components(config)
        if item.name == components.VISION
    )


# ---- backend-agnostic composition ------------------------------------------


def test_composition_is_identical_on_both_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The experiment composes one config; the backend never shapes it.

    Backend selection belongs to the components at load time, so building
    the demo's specs under either setting must produce byte-identical
    configs.
    """
    config = _demo_config("topic_hz=100")

    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", True)
    on_hw = [
        (spec.name, spec.config) for spec in components.build_components(config)
    ]
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    in_sim = [
        (spec.name, spec.config) for spec in components.build_components(config)
    ]

    assert (
        on_hw == in_sim
    ), "experiment-level composition must not depend on the backend"


def test_node_configs_carry_both_backends_side_by_side() -> None:
    """Each node config holds the hardware fields and the sim adjunct.

    The component's factory picks which side it consumes; the experiment
    ships both.
    """
    built = {
        spec.name: spec.config
        for spec in components.build_components(_demo_config())
    }
    camera = built[components.VISION]["camera_config"]
    torque = built[components.TORQUE]

    assert (
        camera["triggered_mode"] is True
    ), "the camera config must carry the hardware trigger"
    assert (
        "sim_config" in camera
    ), "the camera config must carry the sim adjunct"
    assert (
        torque["detect_port"] is True
    ), "the torque config must carry the serial device detection"
    assert "sim_config" in torque, "the torque config must carry the sim signal"


# ---- overrides are config edits --------------------------------------------


def test_topic_hz_writes_every_rate() -> None:
    """One rate override paces every publisher and command loop."""
    config = _demo_config("topic_hz=100")
    built = {
        spec.name: spec.config for spec in components.build_components(config)
    }
    agents = components.build_agents(config)

    assert built[components.VISION]["sampling_hz"] == {
        "image": 100.0,
        "flow": 100.0,
    }, "topic_hz must pace both vision publishers"
    assert (
        built[components.TORQUE]["sampling_hz"] == 100.0
    ), "topic_hz must pace torque publication"
    assert (
        built[components.MAXON]["sampling_hz"] == 100.0
    ), "topic_hz must pace actuator feedback"
    assert all(
        agent.config["command_hz"] == 100.0 for agent in agents
    ), "topic_hz must pace both sine agents"


def test_real_key_override_reaches_the_camera() -> None:
    """A nested config edit lands on the component unchanged."""
    config = _demo_config(
        "+vision.camera_config.sim_config.image_shape=[480,640]"
    )

    sim = _vision(config)["camera_config"]["sim_config"]

    assert sim["image_shape"] == [
        480,
        640,
    ], "the override must reach the simulated camera's own key"


def test_vision_gpu_is_a_real_key_override() -> None:
    """The GPU device is the vision node's own config key."""
    assert (
        _vision(_demo_config("+vision.gpu=1"))["gpu"] == 1
    ), "vision.gpu must reach the vision component"
    assert (
        _vision(_demo_config())["gpu"] == 0
    ), "the shared vision config's device must be the default"


def test_ground_truth_flow_swaps_the_estimator() -> None:
    """The bypass writes the estimator key; nothing else changes."""
    vision = _vision(_demo_config("ground_truth_flow=true"))

    assert vision["ff_estimator_config"] == {
        "estimator": "ground_truth"
    }, "the flag must swap vision to the ground-truth estimator"


def test_non_positive_topic_hz_is_rejected() -> None:
    """A rate that cannot pace anything fails before the components exist."""
    with pytest.raises(ValueError, match="topic_hz must be positive"):
        components.build_components(_demo_config("topic_hz=0"))


def test_sine_amplitude_normalizes_by_the_configured_cap() -> None:
    """The agent's amplitude follows the Maxon cap in the config."""
    demo = components.build_agents(_demo_config())
    doubled = components.build_agents(
        _demo_config("maxon.max_actuation_speed=1000.0")
    )

    assert demo[0].config["amp"] == pytest.approx(
        150.0 / 500.0
    ), "the demo config's 500 RPM cap must normalize the 150 RPM sine"
    assert doubled[0].config["amp"] == pytest.approx(
        150.0 / 1000.0
    ), "an overridden cap must renormalize the sine amplitude"


# ---- vision modes -----------------------------------------------------------


@pytest.mark.parametrize(
    ("image_enabled", "flow_enabled", "expected_topics"),
    [
        (True, False, [components.IMAGES_TOPIC]),
        (False, True, [components.FLOW_TOPIC]),
        (True, True, [components.IMAGES_TOPIC, components.FLOW_TOPIC]),
    ],
)
def test_publish_flags_select_publication_capture_and_viewer_streams(
    image_enabled: bool,
    flow_enabled: bool,
    expected_topics: list[str],
) -> None:
    """The publish flags select publication, capture, and display together."""
    config = _demo_config(
        f"vision.publish.image={str(image_enabled).lower()}",
        f"vision.publish.flow={str(flow_enabled).lower()}",
        "log_full_s=1.0",
    )
    vision = _vision(config)
    viewer = components.build_viewer_config(config)

    assert (
        vision["publish"]["image"] is image_enabled
    ), "Image publication must follow the publish flag."
    assert (
        vision["publish"]["flow"] is flow_enabled
    ), "Flow publication must follow the publish flag."
    assert vision["log_full_s"]["image"] == (
        1.0 if image_enabled else None
    ), "Full image capture must follow the publish flag."
    assert vision["log_full_s"]["flow"] == (
        1.0 if flow_enabled else None
    ), "Full flow capture must follow the publish flag."
    actual_topics = [stream["topic"] for stream in viewer["streams"]]
    assert (
        actual_topics == expected_topics
    ), "Viewer streams must follow the publish flags."


# ---- composed defaults ------------------------------------------------------


def test_composed_vision_config_inlines_the_shared_files() -> None:
    """The node config carries the camera and estimator, no file refs."""
    vision = load_piv_camera_config()

    assert (
        vision["camera_config"]["camera_model"] == "optolution"
    ), "the camera file vision.yaml names must be inlined"
    assert (
        vision["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "the estimator file vision.yaml names must be inlined"
    assert "camera" not in vision, "the file reference must not leak"
    assert "flow_estimator" not in vision, "the file reference must not leak"
    for key in ("image_width", "image_height"):
        assert key not in vision, (
            f"{key} must stay unset: the published image pair follows the "
            "camera's frame"
        )
    assert (
        vision["flow_input_height"],
        vision["flow_input_width"],
    ) == (256, 256), "the estimator input is the node's own scalar key"
    assert (
        vision["flow_height"],
        vision["flow_width"],
    ) == (64, 64), "the published flow grid is the node's own scalar key"


def test_agents_declare_no_measurement() -> None:
    """Open-loop agents read nothing; the clock paces them."""
    agents = components.build_agents(_demo_config())

    assert all(agent.obs_spec == [] for agent in agents), (
        "open-loop viewer-demo agents must declare no measurement of "
        "their own"
    )


# ---- viewer wiring ----------------------------------------------------------


def test_viewer_wiring_does_not_change_the_node_config() -> None:
    """Browser display wiring cannot rewrite the vision node's config."""
    built = components.build_components(_demo_config())
    original = next(
        item.config for item in built if item.name == components.VISION
    )

    wired, _ = _add_viewer_agent(
        built,
        components.build_agents(_demo_config()),
        components.build_viewer_config(_demo_config()),
    )
    after = next(
        item.config for item in wired if item.name == components.VISION
    )

    assert after == original, "Viewer wiring must not edit the node config."


def test_viewer_resizes_only_the_rendered_image_pair() -> None:
    """Only Images has a viewer-local MJPEG resize override."""
    viewer = components.build_viewer_config(_demo_config())
    stream_config = build_stream_config(viewer)
    shapes = {stream.topic: stream.shape for stream in stream_config.streams}

    assert shapes[components.IMAGES_TOPIC] == (
        96,
        192,
    ), "The rendered image pair must contain two 96x96 images side by side."
    assert (
        shapes[components.FLOW_TOPIC] is None
    ), "Flow must preserve the flow_viz rendering resolution."


def test_only_setup_v0_images_request_pixelated_browser_rendering() -> None:
    """Pixelated rendering is opt-in and applies only to raw Images."""
    viewer = components.build_viewer_config(_demo_config())
    stream_config = build_stream_config(viewer)
    specs = {stream.topic: stream for stream in stream_config.streams}
    layout = {
        stream["topic"]: stream for stream in _build_layout(viewer)["streams"]
    }

    assert (
        specs[components.IMAGES_TOPIC].pixelated is True
    ), "The setup-v0 Images stream must request pixelated rendering."
    assert (
        specs[components.FLOW_TOPIC].pixelated is False
    ), "The Flow visualization must retain normal browser interpolation."
    assert (
        layout[components.IMAGES_TOPIC]["pixelated"] is True
    ), "The Images presentation preference must reach the HTML layout."
    assert (
        layout[components.FLOW_TOPIC]["pixelated"] is False
    ), "The Flow layout must not request pixelated rendering."

    (default_spec,) = build_stream_config(
        {"streams": [{"name": "generic", "topic": "/image", "kind": "image"}]}
    ).streams
    assert (
        default_spec.pixelated is False
    ), "Streams without pixelated=true must preserve smooth rendering."


# ---- Hydra composition and dispatch ----------------------------------------


def test_hydra_config_composes_scaling_and_duration_axes() -> None:
    """The public viewer-demo Hydra config supports bounded scaling jobs."""
    resolved = _demo_config(
        "topic_hz=10",
        "vision.publish.image=false",
        "vision.gpu=1",
        "viewer=true",
        "n_episodes=2",
        "max_steps_per_episode=30",
    )

    assert resolved["topic_hz"] == 10, "Hydra must override topic_hz."
    assert (
        resolved["vision"]["publish"]["image"] is False
    ), "Hydra must override the publish flags."
    assert resolved["vision"]["gpu"] == 1, "Hydra must override vision.gpu."
    assert resolved["viewer"] is True, "Hydra must enable the viewer."
    assert resolved["n_episodes"] == 2, "Hydra must set the episode count."
    assert (
        resolved["max_steps_per_episode"] == 30
    ), "Hydra must set the episode step limit."


def test_hydra_default_preserves_component_owned_rates() -> None:
    """An omitted topic_hz must retain the original no-override behavior."""
    resolved = _demo_config()

    assert (
        resolved["topic_hz"] is None
    ), "The default Hydra config must not override component-owned rates."
    assert (
        _vision(resolved)["gpu"] == 0
    ), "A null vision.gpu must keep the shared config's device."


def test_training_run_name_uses_explicit_rate_only_for_multirun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single runs keep default naming while sweeps identify the axes."""
    monkeypatch.setenv("FLOWGAMES_EXPERIMENT_TIMESTAMP", "20260809-120000")
    base = {"topic_hz": 30.0}

    assert (
        run_one_module._run_name(base) is None
    ), "A normal single run must delegate naming to run_demo."
    sweep = {**base, "_hydra_multirun": True}
    assert run_one_module._run_name(sweep) == (
        "viewer_demo_v0_hz30_imgflow_20260809-120000"
    ), "A multirun name must contain the rate and stream axes."


def test_multirun_name_omits_null_topic_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sweep retaining component rates must not invent a rate segment."""
    monkeypatch.setenv("FLOWGAMES_EXPERIMENT_TIMESTAMP", "20260809-120000")
    config = {"topic_hz": None, "_hydra_multirun": True}

    assert run_one_module._run_name(config) == (
        "viewer_demo_v0_imgflow_20260809-120000"
    ), "A null topic_hz must be omitted from the multirun name."


def test_hydra_dispatcher_uses_the_shared_isolated_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Hydra task delegates each job instead of building an environment."""
    calls: list[tuple[Any, str, tuple[str, ...], str, float]] = []

    def record(
        cfg: Any,
        *,
        run_one_module: str,
        port_env_vars: tuple[str, ...],
        temp_prefix: str,
        grace_s: float,
    ) -> None:
        calls.append((cfg, run_one_module, port_env_vars, temp_prefix, grace_s))

    monkeypatch.setattr(dispatcher, "run_resolved_config", record)
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: False)
    cfg = OmegaConf.create({"topic_hz": 30.0})

    dispatcher.main.__wrapped__(cfg)

    assert len(calls) == 1, "Each Hydra job must dispatch exactly one child."
    assert (
        calls[0][0]["topic_hz"] == 30.0
    ), "The resolved config must reach the dispatcher."
    assert (
        calls[0][0]["_hydra_multirun"] is False
    ), "A single run must be identified for the isolated child."
    assert calls[0][1].endswith(
        ".setup_v0.run_one"
    ), "The isolated child must use the setup-v0 run_one module."
    assert len(calls[0][2]) == 6, "Every runtime TCP endpoint must be isolated."
    assert calls[0][4] >= 60.0, (
        "The SIGTERM-to-SIGKILL grace must cover the demo's teardown "
        "(30s request_shutdown budget + sweep + goggles/W&B flush)."
    )


@pytest.fixture
def progress(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Capture driver messages without starting a logging transport."""
    logger = MagicMock()
    monkeypatch.setattr(dispatcher, "progress", logger)
    monkeypatch.setattr(dispatcher, "attach_console", lambda: None)
    return logger


def test_single_unbounded_run_logs_ctrl_c_hint(
    monkeypatch: pytest.MonkeyPatch, progress: MagicMock
) -> None:
    """An unbounded single run tells the user how to stop it."""
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: False)
    monkeypatch.setattr(
        dispatcher, "run_resolved_config", lambda *_a, **_k: None
    )

    dispatcher.main.__wrapped__(
        OmegaConf.create({"n_episodes": None, "max_steps_per_episode": None})
    )

    output = "\n".join(str(call) for call in progress.mock_calls)
    assert (
        "[viewer-demo] starting setup-v0" in output
    ), "A single run must announce startup before launching its child."
    assert (
        "[viewer-demo] press Ctrl-C to stop" in output
    ), "An unbounded run must explain how to stop it."


def test_single_bounded_run_omits_ctrl_c_hint(
    monkeypatch: pytest.MonkeyPatch, progress: MagicMock
) -> None:
    """A bounded single run does not suggest manual termination."""
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: False)
    monkeypatch.setattr(
        dispatcher, "run_resolved_config", lambda *_a, **_k: None
    )

    dispatcher.main.__wrapped__(
        OmegaConf.create({"n_episodes": 2, "max_steps_per_episode": 300})
    )

    output = "\n".join(str(call) for call in progress.mock_calls)
    assert (
        "[viewer-demo] starting setup-v0" in output
    ), "A bounded single run must still announce startup."
    assert (
        "press Ctrl-C" not in output
    ), "A bounded run must not suggest that manual termination is required."


def test_multirun_relies_on_hydra_progress_output(
    monkeypatch: pytest.MonkeyPatch, progress: MagicMock
) -> None:
    """Sweep jobs do not duplicate Hydra's existing progress output."""
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: True)
    monkeypatch.setattr(
        dispatcher, "run_resolved_config", lambda *_a, **_k: None
    )

    dispatcher.main.__wrapped__(
        OmegaConf.create({"topic_hz": 30.0, "max_steps_per_episode": 300})
    )

    assert (
        not progress.mock_calls
    ), "A sweep job must rely on Hydra's progress line without duplicating it."


def test_multirun_requires_a_finite_episode_step_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sweep must reject an unbounded job before launching its child."""
    launched = False

    def record(*_: Any, **__: Any) -> None:
        nonlocal launched
        launched = True

    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: True)
    monkeypatch.setattr(dispatcher, "run_resolved_config", record)

    with pytest.raises(ValueError, match="finite max_steps_per_episode"):
        dispatcher.main.__wrapped__(
            OmegaConf.create({"max_steps_per_episode": None})
        )

    assert not launched, "An unbounded sweep must not launch a child process."


def test_dispatcher_marks_a_bounded_multirun_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child receives Hydra's multirun status for run-name selection."""
    observed: list[Any] = []

    def record(cfg: Any, **_: Any) -> None:
        observed.append(cfg)

    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: True)
    monkeypatch.setattr(dispatcher, "run_resolved_config", record)

    dispatcher.main.__wrapped__(
        OmegaConf.create({"topic_hz": None, "max_steps_per_episode": 30})
    )

    assert len(observed) == 1, "A bounded sweep job must launch once."
    assert (
        observed[0]["_hydra_multirun"] is True
    ), "The isolated child must know it belongs to a multirun."


def test_run_one_loads_resolved_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The isolated child loads the fully resolved Hydra configuration."""
    config = {"topic_hz": 30.0}
    path = tmp_path / "resolved.yaml"
    OmegaConf.save(OmegaConf.create(config), path)
    observed: list[dict[str, Any]] = []
    monkeypatch.setattr(run_one_module, "run_one", observed.append)

    run_one_module.run_config_file(str(path))

    assert observed == [config], "The child must execute the resolved YAML."

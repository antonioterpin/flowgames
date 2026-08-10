"""Hydra and vision-scaling configuration tests for viewer-demo setup-v0."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

import experiments.viewer_demo.common.vision as vision_module
from experiments.viewer_demo.common.assemble import _add_viewer_agent
from experiments.viewer_demo.common.vision import VisionMode
from experiments.viewer_demo.setup_v0 import components
from flowgames.viewer.app import _build_layout, build_stream_config

dispatcher = importlib.import_module("experiments.viewer_demo.setup_v0.run")
run_one_module = importlib.import_module(
    "experiments.viewer_demo.setup_v0.run_one"
)


@pytest.fixture(autouse=True)
def _simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build the camera configuration through the simulation branch."""
    monkeypatch.setattr(vision_module, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(components, "RUN_ON_HARDWARE", False)
    monkeypatch.delenv("FLOWGAMES_VISION_RESOLUTION", raising=False)


@pytest.mark.parametrize(
    ("mode", "image_enabled", "flow_enabled", "expected_topics"),
    [
        ("images", True, False, [components.IMAGES_TOPIC]),
        ("flow", False, True, [components.FLOW_TOPIC]),
        (
            "images_flow",
            True,
            True,
            [components.IMAGES_TOPIC, components.FLOW_TOPIC],
        ),
    ],
)
def test_modes_select_publication_logging_and_viewer_streams(
    mode: str,
    image_enabled: bool,
    flow_enabled: bool,
    expected_topics: list[str],
) -> None:
    """Each mode consistently selects publication, capture, and display."""
    built = components.build_components(
        image_shape=512,
        vision_mode=cast(VisionMode, mode),
        log_full_s=1.0,
    )
    vision = next(
        item.config for item in built if item.name == components.VISION
    )
    viewer = components.build_viewer_config(vision_mode=cast(VisionMode, mode))

    assert (
        vision["publish"]["image"] is image_enabled
    ), "Image publication must follow vision_mode."
    assert (
        vision["publish"]["flow"] is flow_enabled
    ), "Flow publication must follow vision_mode."
    assert vision["log_full_s"]["image"] == (
        1.0 if image_enabled else None
    ), "Full image capture must follow vision_mode."
    assert vision["log_full_s"]["flow"] == (
        1.0 if flow_enabled else None
    ), "Full flow capture must follow vision_mode."
    actual_topics = [stream["topic"] for stream in viewer["streams"]]
    assert (
        actual_topics == expected_topics
    ), "Viewer streams must follow vision_mode."


@pytest.mark.parametrize("image_shape", [256, 1024])
def test_scaling_shape_sizes_every_stage_of_the_pipeline(
    image_shape: int,
) -> None:
    """One resolution drives acquisition, estimation, and publication."""
    vision = next(
        item.config
        for item in components.build_components(
            topic_hz=100.0, image_shape=image_shape
        )
        if item.name == components.VISION
    )
    estimator = vision["ff_estimator_config"]["config"]
    sim = vision["camera_config"]["sim_config"]

    assert sim["image_shape"] == [
        image_shape,
        image_shape,
    ], "SynthPix must acquire at the requested pipeline resolution."
    assert (
        vision["camera_config"]["image_width"],
        vision["camera_config"]["image_height"],
    ) == (
        image_shape,
        image_shape,
    ), "The camera must advertise the requested acquisition resolution."
    assert (
        estimator["preprocess"][0]["target_height"],
        estimator["preprocess"][0]["target_width"],
    ) == (
        image_shape,
        image_shape,
    ), "Estimator preprocessing must follow the pipeline resolution."
    assert vision["image_display_shape"] == (
        image_shape,
        image_shape,
    ), "Published image payloads must follow the pipeline resolution."
    assert (vision["flow_height"], vision["flow_width"]) == (
        image_shape,
        image_shape,
    ), "Published flow payloads must follow the pipeline resolution."
    assert (
        estimator["postprocess"][0]["target_height"],
        estimator["postprocess"][0]["target_width"],
    ) == (
        image_shape,
        image_shape,
    ), "Flow postprocessing must follow the pipeline resolution."


@pytest.mark.parametrize("image_shape", [256, 1024])
def test_acquired_frame_fits_the_generated_particle_field(
    image_shape: int,
) -> None:
    """The generator's window scales, so no frame is cropped back down."""
    sim = next(
        item.config
        for item in components.build_components(image_shape=image_shape)
        if item.name == components.VISION
    )["camera_config"]["sim_config"]
    height, width = sim["image_shape"]
    offset_y, offset_x = sim["img_offset"]
    bounds_y, bounds_x = sim["position_bounds"]

    assert (
        height + offset_y <= bounds_y
    ), "The acquired window's height must fit the rendered particle field."
    assert (
        width + offset_x <= bounds_x
    ), "The acquired window's width must fit the rendered particle field."
    assert (offset_y, offset_x) == (
        (bounds_y - height) // 2,
        (bounds_x - width) // 2,
    ), "The acquired window must sit at the center of the particle field."


def test_pregenerated_pool_spends_one_memory_budget() -> None:
    """Every resolution pre-generates the pair memory of the default one."""

    def pool(image_shape: int) -> int:
        sim = next(
            item.config
            for item in components.build_components(image_shape=image_shape)
            if item.name == components.VISION
        )["camera_config"]["sim_config"]
        return int(sim["pregenerate_pairs"])

    assert pool(256) == 64, "The default resolution must keep the 64-pair pool."
    assert (
        pool(512) == 16
    ), "A 512-pixel pipeline must hold the 256-pixel pool's memory in 16 pairs."
    assert (
        pool(1024) == 4
    ), "A 1024-pixel pipeline must hold the same memory in 4 pairs."
    assert (
        pool(4096) == 1
    ), "A resolution past the budget must still pre-generate one pair."


def test_default_shape_preserves_established_publisher_outputs() -> None:
    """A null image_shape keeps the shipped 256-pixel pipeline."""
    vision = next(
        item.config
        for item in components.build_components(image_shape=None)
        if item.name == components.VISION
    )
    estimator = vision["ff_estimator_config"]["config"]

    assert vision["camera_config"]["sim_config"]["image_shape"] == [
        256,
        256,
    ], "A null image_shape must keep the shipped acquisition resolution."
    assert vision["image_display_shape"] == (
        256,
        256,
    ), "A null image_shape must publish at the shipped resolution."
    assert (vision["flow_height"], vision["flow_width"]) == (
        64,
        64,
    ), "A null image_shape must preserve the established 64x64 flow output."
    assert (
        estimator["postprocess"][0]["target_height"],
        estimator["postprocess"][0]["target_width"],
    ) == (64, 64), "DIS-JAX postprocessing must retain its 64x64 default."


def test_environment_resolution_supplies_the_default_pipeline_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FLOWGAMES_VISION_RESOLUTION supplies the pipeline's default shape."""
    monkeypatch.setenv("FLOWGAMES_VISION_RESOLUTION", "512")
    vision = next(
        item.config
        for item in components.build_components(image_shape=None)
        if item.name == components.VISION
    )

    assert vision["camera_config"]["sim_config"]["image_shape"] == [
        512,
        512,
    ], "The environment resolution must size acquisition."
    assert (
        vision["ff_estimator_config"]["config"]["preprocess"][0][
            "target_height"
        ]
        == 512
    ), "The environment resolution must size the estimator input too."


@pytest.mark.parametrize("image_shape", [250, 0, -256])
def test_resolution_off_the_camera_roi_step_is_rejected(
    image_shape: int,
) -> None:
    """A width the camera cannot take is refused at configuration time."""
    with pytest.raises(ValueError, match="multiple of 4"):
        components.build_components(image_shape=image_shape)


def test_resolution_below_the_estimator_minimum_is_rejected() -> None:
    """A pipeline too small to match a patch is refused before it runs."""
    assert vision_module._MIN_ESTIMATOR_INPUT == 152, (
        "the shipped dis_jax settings halve the input three times and match "
        "19-pixel patches, so their minimum input is 152 (documented in "
        "docs/experiments/setup_v0/viewer_demo.md)"
    )
    with pytest.raises(ValueError, match="below the 152 the flow estimator"):
        components.build_components(image_shape=148)


@pytest.mark.parametrize(
    ("vision_mode", "ground_truth_flow", "estimator"),
    [("images", False, "dis_jax"), ("images_flow", True, "ground_truth")],
)
def test_runs_without_flow_estimation_accept_any_resolution(
    vision_mode: str, ground_truth_flow: bool, estimator: str
) -> None:
    """The estimator's minimum binds only when the estimator runs."""
    vision = next(
        item.config
        for item in components.build_components(
            image_shape=16,
            vision_mode=cast(VisionMode, vision_mode),
            ground_truth_flow=ground_truth_flow,
        )
        if item.name == components.VISION
    )

    assert vision["publish"]["flow"] == (
        vision_mode != "images"
    ), "The mode must decide whether a flow field is published at all."
    assert (
        vision["ff_estimator_config"]["estimator"] == estimator
    ), "A waived minimum must come with no live flow estimation."
    assert vision["image_display_shape"] == (
        16,
        16,
    ), "A run that estimates no flow must accept a tiny pipeline."


def test_hardware_keeps_its_calibrated_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On hardware the resolution starts after the sensor.

    The crop, its offsets and the homography are one calibration result, so
    the scaling axis sizes what follows the camera and leaves the camera
    where the calibration put it.
    """
    monkeypatch.setattr(vision_module, "RUN_ON_HARDWARE", True)
    vision = vision_module.build_vision_config(image_shape=512)
    camera = vision["camera_config"]

    assert (camera["image_width"], camera["image_height"]) == (
        1156,
        904,
    ), "The calibrated crop must not follow the scaling axis."
    assert (camera["offset_x"], camera["offset_y"]) == (
        172,
        168,
    ), "The calibrated offsets must not follow the scaling axis."
    assert "sim_config" not in camera, "Hardware must not carry a sim camera."
    assert (
        vision["ff_estimator_config"]["config"]["preprocess"][0][
            "target_height"
        ]
        == 512
    ), "The estimator input must follow the scaling axis on hardware too."
    assert vision["image_display_shape"] == (
        512,
        512,
    ), "The published payload must follow the scaling axis on hardware too."


def test_non_positive_topic_hz_is_rejected() -> None:
    """A rate that cannot pace anything fails before the components exist."""
    with pytest.raises(ValueError, match="topic_hz must be positive"):
        components.build_components(image_shape=256, topic_hz=0.0)


def test_gpu_rate_and_normal_agent_observations_are_preserved() -> None:
    """Scaling controls reach components without manufacturing vision agents."""
    built = components.build_components(
        topic_hz=100.0, image_shape=256, vision_gpu=1
    )
    by_name = {item.name: item.config for item in built}
    agents = components.build_agents(topic_hz=100.0)

    assert (
        by_name[components.VISION]["gpu"] == 1
    ), "vision_gpu must reach the vision component."
    assert by_name[components.VISION]["sampling_hz"] == {
        "image": 100.0,
        "flow": 100.0,
    }, "topic_hz must pace both vision publishers."
    assert (
        by_name[components.VISION]["camera_config"]["sim_config"]["frame_rate"]
        == 100.0
    ), "topic_hz must pace simulated acquisition."
    assert (
        by_name[components.TORQUE]["sampling_hz"] == 100.0
    ), "topic_hz must pace torque publication."
    assert (
        by_name[components.MAXON]["sampling_hz"] == 100.0
    ), "topic_hz must pace actuator feedback."
    assert all(
        agent.config["command_hz"] == 100.0 for agent in agents
    ), "topic_hz must pace both sine agents."
    torque_only = all(
        agent.obs_spec == [components.TORQUE_TOPIC] for agent in agents
    )
    assert (
        torque_only
    ), "Normal viewer-demo agents must continue to observe torque only."


def test_viewer_wiring_does_not_change_payload_shape() -> None:
    """Browser display wiring cannot rewrite the benchmark payload shape."""
    built = components.build_components(image_shape=1024)
    original = next(
        item.config for item in built if item.name == components.VISION
    )["image_display_shape"]

    wired, _ = _add_viewer_agent(
        built, components.build_agents(), components.build_viewer_config()
    )
    after = next(
        item.config for item in wired if item.name == components.VISION
    )["image_display_shape"]

    assert original == (1024, 1024), "The configured payload shape must be set."
    assert after == original, "Viewer wiring must not rewrite payload shape."


def test_viewer_resizes_only_the_rendered_image_pair() -> None:
    """Only Images has a viewer-local MJPEG resize override."""
    viewer = components.build_viewer_config()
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
    viewer = components.build_viewer_config()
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


def test_hydra_config_composes_scaling_and_duration_axes() -> None:
    """The public viewer-demo Hydra config supports bounded scaling jobs."""
    with initialize_config_module(
        config_module="experiments.viewer_demo.setup_v0.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "image_shape=512",
                "topic_hz=10",
                "vision_mode=flow",
                "vision_gpu=1",
                "viewer=true",
                "n_episodes=2",
                "max_steps_per_episode=30",
            ],
        )
    resolved = OmegaConf.to_container(cfg, resolve=True)

    assert isinstance(resolved, dict), "Hydra must compose a mapping."
    assert resolved["image_shape"] == 512, "Hydra must override image_shape."
    assert resolved["topic_hz"] == 10, "Hydra must override topic_hz."
    assert resolved["vision_mode"] == "flow", "Hydra must override the mode."
    assert resolved["vision_gpu"] == 1, "Hydra must override vision_gpu."
    assert resolved["viewer"] is True, "Hydra must enable the viewer."
    assert resolved["n_episodes"] == 2, "Hydra must set the episode count."
    assert (
        resolved["max_steps_per_episode"] == 30
    ), "Hydra must set the episode step limit."


def test_hydra_default_preserves_component_owned_rates() -> None:
    """An omitted topic_hz must retain the original no-override behavior."""
    with initialize_config_module(
        config_module="experiments.viewer_demo.setup_v0.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")

    assert (
        cfg.topic_hz is None
    ), "The default Hydra config must not override component-owned rates."
    assert (
        cfg.image_shape is None
    ), "The default Hydra config must not override vision output shapes."


def test_training_run_name_uses_explicit_rate_only_for_multirun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single runs keep default naming while sweeps identify scaling axes."""
    monkeypatch.setenv("FLOWGAMES_EXPERIMENT_TIMESTAMP", "20260809-120000")
    base = {
        "image_shape": 256,
        "topic_hz": 30.0,
        "vision_mode": "images_flow",
    }

    assert (
        run_one_module._run_name(base) is None
    ), "A normal single run must delegate naming to run_demo."
    sweep = {**base, "_hydra_multirun": True}
    assert run_one_module._run_name(sweep) == (
        "viewer_demo_v0_shape256_hz30_images_flow_20260809-120000"
    ), "A multirun name must contain all scaling axes."


def test_multirun_name_omits_null_topic_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sweep retaining component rates must not invent a rate segment."""
    monkeypatch.setenv("FLOWGAMES_EXPERIMENT_TIMESTAMP", "20260809-120000")
    config = {
        "image_shape": 256,
        "topic_hz": None,
        "vision_mode": "images_flow",
        "_hydra_multirun": True,
    }

    assert run_one_module._run_name(config) == (
        "viewer_demo_v0_shape256_images_flow_20260809-120000"
    ), "A null topic_hz must be omitted from the multirun name."


def test_multirun_name_omits_null_image_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sweep retaining image defaults must not invent a shape segment."""
    monkeypatch.setenv("FLOWGAMES_EXPERIMENT_TIMESTAMP", "20260809-120000")
    config = {
        "image_shape": None,
        "topic_hz": 30.0,
        "vision_mode": "images_flow",
        "_hydra_multirun": True,
    }

    assert run_one_module._run_name(config) == (
        "viewer_demo_v0_hz30_images_flow_20260809-120000"
    ), "A null image_shape must be omitted from the multirun name."


def test_hydra_dispatcher_uses_the_shared_isolated_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Hydra task delegates each job instead of building an environment."""
    calls: list[tuple[Any, str, tuple[str, ...], str]] = []

    def record(
        cfg: Any,
        *,
        run_one_module: str,
        port_env_vars: tuple[str, ...],
        temp_prefix: str,
    ) -> None:
        calls.append((cfg, run_one_module, port_env_vars, temp_prefix))

    monkeypatch.setattr(dispatcher, "run_resolved_config", record)
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: False)
    cfg = OmegaConf.create({"image_shape": 256})

    dispatcher.main.__wrapped__(cfg)

    assert len(calls) == 1, "Each Hydra job must dispatch exactly one child."
    assert (
        calls[0][0]["image_shape"] == 256
    ), "The resolved config must reach the dispatcher."
    assert (
        calls[0][0]["_hydra_multirun"] is False
    ), "A single run must be identified for the isolated child."
    assert calls[0][1].endswith(
        ".setup_v0.run_one"
    ), "The isolated child must use the setup-v0 run_one module."
    assert len(calls[0][2]) == 6, "Every runtime TCP endpoint must be isolated."


def test_single_unbounded_run_prints_ctrl_c_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unbounded single run tells the user how to stop it."""
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: False)
    monkeypatch.setattr(
        dispatcher, "run_resolved_config", lambda *_a, **_k: None
    )

    dispatcher.main.__wrapped__(
        OmegaConf.create({"n_episodes": None, "max_steps_per_episode": None})
    )

    output = capsys.readouterr().out
    assert (
        "[viewer-demo] starting setup-v0" in output
    ), "A single run must announce startup before launching its child."
    assert (
        "[viewer-demo] press Ctrl-C to stop" in output
    ), "An unbounded run must explain how to stop it."


def test_single_bounded_run_omits_ctrl_c_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bounded single run does not suggest manual termination."""
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: False)
    monkeypatch.setattr(
        dispatcher, "run_resolved_config", lambda *_a, **_k: None
    )

    dispatcher.main.__wrapped__(
        OmegaConf.create({"n_episodes": 2, "max_steps_per_episode": 300})
    )

    output = capsys.readouterr().out
    assert (
        "[viewer-demo] starting setup-v0" in output
    ), "A bounded single run must still announce startup."
    assert (
        "press Ctrl-C" not in output
    ), "A bounded run must not suggest that manual termination is required."


def test_multirun_relies_on_hydra_progress_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Sweep jobs do not duplicate Hydra's existing progress output."""
    monkeypatch.setattr(dispatcher, "_is_multirun", lambda: True)
    monkeypatch.setattr(
        dispatcher, "run_resolved_config", lambda *_a, **_k: None
    )

    dispatcher.main.__wrapped__(
        OmegaConf.create(
            {
                "image_shape": 256,
                "topic_hz": 30.0,
                "vision_mode": "flow",
                "max_steps_per_episode": 300,
            }
        )
    )

    assert (
        capsys.readouterr().out == ""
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
        OmegaConf.create(
            {
                "image_shape": 256,
                "topic_hz": None,
                "vision_mode": "images_flow",
                "max_steps_per_episode": 30,
            }
        )
    )

    assert len(observed) == 1, "A bounded sweep job must launch once."
    assert (
        observed[0]["_hydra_multirun"] is True
    ), "The isolated child must know it belongs to a multirun."


def test_run_one_loads_resolved_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The isolated child loads the fully resolved Hydra configuration."""
    config = {
        "image_shape": 256,
        "vision_mode": "images_flow",
        "vision_gpu": 0,
        "topic_hz": 30.0,
    }
    path = tmp_path / "resolved.yaml"
    OmegaConf.save(OmegaConf.create(config), path)
    observed: list[dict[str, Any]] = []
    monkeypatch.setattr(run_one_module, "run_one", observed.append)

    run_one_module.run_config_file(str(path))

    assert observed == [config], "The child must execute the resolved YAML."

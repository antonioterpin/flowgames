"""Tests for the drag_control node-config composition.

The experiment composes every node config from the shared component
files: device configs resolve through the shared loader (so the
machine-local overlay applies), the vision node starts from the shared
component defaults with the experiment's ``vision`` section merged on
top, and the flow-estimator files carry only the algorithm. The agent's
declared observation shapes follow the composed configs rather than
repeating them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module

from experiments.drag_control.setup_v0.build_config import (
    build_env_config as build_env_config_v0,
)
from experiments.drag_control.setup_v0.build_config import (
    build_viewer_config as build_viewer_config_v0,
)
from experiments.drag_control.setup_v0.configs import network as network_v0
from experiments.drag_control.setup_v0.launcher_fns import launcher_fns
from experiments.drag_control.setup_v0.process_configs import (
    build_process_configs as build_process_configs_v0,
)
from experiments.drag_control.setup_v0.reward_fns import reward_fns
from experiments.drag_control.setup_v1.build_config import (
    build_env_config as build_env_config_v1,
)
from experiments.drag_control.setup_v1.configs import network as network_v1
from experiments.drag_control.setup_v1.process_configs import (
    build_process_configs as build_process_configs_v1,
)
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.node_configs import (
    load_filter_bank_config,
    load_vision_config,
)
from experiments.shared.viewer import maybe_add_viewer
from flowgames.environment.types import INJECTED_KEYS_KEY
from flowgames.vision.utils import input_checks as vision_input_checks


def _compose(
    estimator: str, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Compose a vision config with the test's bus topics.

    Args:
        estimator: Flow-estimator name to resolve.
        overrides: Optional config edits.

    Returns:
        The composed vision-node config dict.
    """
    return load_vision_config(
        estimator=estimator,
        image_topic="vision.images",
        flow_topic="vision.flow",
        overrides=overrides,
    )


def test_vision_config_composes_from_the_shared_files() -> None:
    """The camera comes from the shared component file, topics are set."""
    config = _compose("dis_jax")

    camera = config["camera_config"]
    assert (
        camera["camera_model"] == "optolution"
    ), "The camera must come from the shared component file."
    assert (
        "sim_config" in camera
    ), "The sim adjunct must ride along so the node runs in simulation."
    assert "homography" not in camera, (
        "Machine-local calibration must come from local.yaml, not the "
        "committed config."
    )
    assert (
        config["flow_topic"] == "vision.flow"
    ), "The experiment's bus topics must be written into the node config."


def test_estimator_names_resolve_to_variant_or_shared_default() -> None:
    """Names map to drag_control variants, else the shared default."""
    default = _compose("dis_jax")
    assert (
        default["ff_estimator_config"]["estimator"] == "dis_jax"
    ), "The default name must resolve to the shared component default."

    star = _compose("dis_jax_star")
    assert (
        star["ff_estimator_config"]["config"]["patch_size"] == 11
    ), "A variant name must load the drag_control variant file."

    consensus = _compose("admm_huber_dis")
    members = consensus["ff_estimator_config"]["config"]["estimators_list_path"]
    assert Path(members).is_file(), (
        "The consensus member bank must resolve to an existing file "
        "independent of the working directory."
    )

    with pytest.raises(ValueError, match="Unknown flow estimator"):
        _compose("no_such_estimator")


def test_estimator_files_carry_no_shapes() -> None:
    """Every shape the node runs at is a node key, never a resize step."""
    for name in ("dis_jax", "dis_jax_star", "admm_huber_dis"):
        config = _compose(name)
        estimator = config["ff_estimator_config"]["config"]
        steps = [
            step["name"]
            for key in ("preprocess", "postprocess")
            for step in estimator.get(key, [])
        ]
        assert "resize_image" not in steps, (
            f"Estimator '{name}' must not resize its input; the input "
            "shape is a vision-node key."
        )
        assert "resize_flow" not in steps, (
            f"Estimator '{name}' must not resize its output; the flow "
            "grid is a vision-node key."
        )


def test_overrides_edit_the_composed_config() -> None:
    """The experiment's section edits values; nulled keys fall back."""
    config = _compose(
        "dis_jax", overrides={"flow_height": 32, "publish": {"image": None}}
    )

    assert (
        config["flow_height"] == 32
    ), "A section value must override the shared default."
    assert (
        config["publish"]["image"] is True
    ), "A nulled key must fall back to the shared default."


def _shipped_vision_section(
    setup: str, *, observations: str = "[torque,flow]"
) -> dict[str, Any]:
    """The vision section of a setup's shipped Hydra config.

    Args:
        setup: ``"setup_v0"`` or ``"setup_v1"``.
        observations: The selected agent's ``agent.observations`` override.

    Returns:
        The resolved ``vision`` section as a plain dict.
    """
    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "vision.flow_input_height=256",
                f"agent.observations={observations}",
            ],
        )
    section = cast(dict[str, Any], cfg.vision)
    assert (
        section["flow_input_height"] == 256
    ), "The documented shape overrides must land without a + prefix."
    return {
        key: (dict(value) if hasattr(value, "keys") else value)
        for key, value in section.items()
    }


def _process_configs_for_demand(
    setup: str, *, flow_field: bool, vision: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Build one setup with the requested agent and vision-stream demand.

    Args:
        setup: Drag-control setup name, either ``setup_v0`` or ``setup_v1``.
        flow_field: Whether the agent observes the flow grid (besides the
            filtered torque).
        vision: Explicit vision publish and logging controls.

    Returns:
        The selected setup's process configuration mapping.
    """
    common = {
        "agent_type": "ppo",
        "observations": (
            frozenset({"torque.filtered", "vision.flow"})
            if flow_field
            else frozenset({"torque.filtered"})
        ),
        "estimator": "dis_jax",
        "vision_overrides": vision,
        "max_episodes": 1,
        "max_steps_per_episode": 1,
        "model_save_path": "/tmp/model",
        "logdir": "/tmp/logs",
    }
    if setup == "setup_v0":
        return build_process_configs_v0(**common)
    return build_process_configs_v1(
        layout=build_motor_layout(
            prop_ids=[19],
            prop_speeds_rpm=[300.0],
            cylinder_ids=[1],
            cylinder_max_rpm=150.0,
        ),
        **common,
    )


_NO_VISION = {
    "publish": {"image": False, "flow": False},
    "log": {"image": False, "flow": False},
}


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_no_stream_demand_omits_vision_process(setup: str) -> None:
    """Verify no observation or diagnostic demand starts no camera.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    configs = _process_configs_for_demand(
        setup, flow_field=False, vision=_NO_VISION
    )
    assert "vision" not in configs, "No stream demand must omit vision."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_shipped_agent_without_flow_omits_vision_process(setup: str) -> None:
    """Verify the shipped flow-disabled config requires no vision process.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    configs = _process_configs_for_demand(
        setup,
        flow_field=False,
        vision=_shipped_vision_section(setup, observations="[torque]"),
    )
    assert (
        "vision" not in configs
    ), "The shipped torque-only config must omit vision."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_flow_observation_keeps_vision_and_flow_active(setup: str) -> None:
    """Verify agent flow demand activates vision and flow publication.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    configs = _process_configs_for_demand(
        setup, flow_field=True, vision=_NO_VISION
    )
    vision = configs["vision"]["config"]
    assert (
        vision["publish"]["flow"] is True
    ), "An agent flow observation requires flow publication."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_image_only_keeps_vision_without_flow_estimator(setup: str) -> None:
    """Verify image-only demand retains vision without activating flow.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    configs = _process_configs_for_demand(
        setup,
        flow_field=False,
        vision={
            "publish": {"image": True, "flow": False},
            "log": {"image": False, "flow": False},
        },
    )
    vision = configs["vision"]["config"]
    assert (
        vision["publish"]["image"] is True
    ), "Image-only demand must retain image publication."
    assert (
        vision["publish"]["flow"] is False
    ), "Image-only demand must not publish flow."
    assert (
        vision["log"]["flow"] is False
    ), "Image-only demand must not activate flow through logging."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_explicit_flow_logging_keeps_vision(setup: str) -> None:
    """Verify explicit flow diagnostics retain the vision process.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    configs = _process_configs_for_demand(
        setup,
        flow_field=False,
        vision={
            "publish": {"image": False, "flow": False},
            "log": {"image": False, "flow": True},
        },
    )
    assert "vision" in configs, "Explicit flow logging must retain vision."


def test_numeric_viewer_alone_does_not_add_vision() -> None:
    """Verify the numeric drag-control viewer creates no vision demand.

    Returns:
        None.
    """
    configs = _process_configs_for_demand(
        "setup_v0", flow_field=False, vision=_NO_VISION
    )
    maybe_add_viewer(
        build_viewer_config_v0(),
        process_configs=configs,
        launcher_fns=launcher_fns,
        reward_fns=reward_fns,
    )
    assert (
        "vision" not in configs
    ), "The numeric viewer alone must not add vision demand."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_no_vision_omits_lifecycle_command(setup: str) -> None:
    """Verify absent vision is omitted from lifecycle command dispatch.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    if setup == "setup_v0":
        config = build_env_config_v0(
            training_run_name="run",
            max_episodes=1,
            max_steps_per_episode=1,
            prop_baseline=0.23,
            reset_settle_s=1.0,
            experiment_name="test",
            reset_sim=False,
            vision_required=False,
        )
    else:
        config = build_env_config_v1(
            training_run_name="run",
            layout=build_motor_layout(
                prop_ids=[19],
                prop_speeds_rpm=[300.0],
                cylinder_ids=[1],
                cylinder_max_rpm=150.0,
            ),
            max_episodes=1,
            max_steps_per_episode=1,
            reset_settle_s=1.0,
            experiment_name="test",
            reset_sim=False,
            vision_required=False,
        )
    assert (
        "vision" not in config["command_topics"]
    ), "An omitted vision process must receive no lifecycle commands."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_shipped_vision_section_overrides_the_shared_defaults(
    setup: str,
) -> None:
    """The shipped section composes and lands on the node config."""
    overrides = _shipped_vision_section(setup)
    config = _compose("dis_jax", overrides=overrides)

    assert (
        config["flow_input_height"] == 256
    ), "The Hydra override must reach the composed node config."
    assert (config["flow_height"], config["flow_width"]) == (
        16,
        16,
    ), "The experiment's flow grid must override the shared default."
    assert config["publish"] == {
        "image": False,
        "flow": True,
        "seeding_density": False,
    }, "The experiment publishes only the flow stream."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_shipped_flow_diagnostics_follow_agent_demand(setup: str) -> None:
    """Verify default flow diagnostics follow the agent's flow demand.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config", overrides=["agent.observations=[torque]"]
        )
    assert (
        cfg.vision.publish.flow is False
    ), "Default flow publication must follow a flow-free observation set."
    assert (
        cfg.vision.log.flow is False
    ), "Default flow logging must follow a flow-free observation set."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_explicit_hydra_flow_diagnostics_override_agent_default(
    setup: str,
) -> None:
    """Verify explicit diagnostics override the flow-disabled default.

    Args:
        setup: Drag-control setup under test.

    Returns:
        None.
    """
    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=["agent.observations=[torque]", "vision.log.flow=true"],
        )
    assert (
        cfg.vision.publish.flow is False
    ), "Overriding flow logging must not implicitly publish flow."
    assert (
        cfg.vision.log.flow is True
    ), "An explicit flow logging override must be preserved."


def test_v0_process_configs_resolve_devices_through_the_loader() -> None:
    """Device configs are loaded dicts and the obs follow the vision keys."""
    configs = build_process_configs_v0(
        agent_type="ppo",
        observations=frozenset({"torque.filtered", "vision.flow"}),
        estimator="dis_jax",
        vision_overrides={"flow_height": 8, "flow_width": 12},
        max_episodes=1,
        max_steps_per_episode=1,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
    )

    for node, model in (
        ("propellers", "Apisqueen"),
        ("cylinder", "Maxon"),
    ):
        config = configs[node]["config"]
        assert isinstance(config, dict), (
            f"The {node} config must be a loaded dict so the machine "
            "overlay applies."
        )
        assert (
            config["actuator_model"] == model
        ), f"The {node} node must load the shared {model} config."
    assert isinstance(configs["torque"]["config"], dict), (
        "The torque config must be a loaded dict so the machine overlay "
        "applies."
    )

    obs_shapes = configs["agent0"]["config"]["env_wrapper_config"]["obs_shapes"]
    assert obs_shapes["vision.flow"] == (
        8,
        12,
        2,
    ), "The flow observation must follow the composed vision config."
    assert obs_shapes["cylinder.speed"] == (
        1,
    ), "The v0 Maxon node publishes a single motor speed."


def test_v1_process_configs_inject_the_layout() -> None:
    """The motors config carries the layout; obs spans every motor."""
    layout = build_motor_layout(
        prop_ids=[19, 20],
        prop_speeds_rpm=[300.0, -300.0],
        cylinder_ids=[1, 2],
        cylinder_max_rpm=150.0,
    )
    configs = build_process_configs_v1(
        agent_type="dreamer",
        layout=layout,
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=1,
        max_steps_per_episode=1,
        model_save_path="/tmp/model",
        logdir="/tmp/logs",
    )

    motors = configs["motors"]["config"]
    assert motors["motor_ids"] == [
        1,
        2,
        19,
        20,
    ], "The motors config must carry the layout's cylinders-first ids."
    assert (
        motors["actuator_model"] == "MyActuator"
    ), "The motors node must load the shared MyActuator config."

    obs_shapes = configs["agent0"]["config"]["env_wrapper_config"]["obs_shapes"]
    assert obs_shapes["motors.speed"] == (
        layout.n_total,
    ), "The motor-speed observation must span every motor on the bus."

    filter_bank = configs["filter_bank"]["config"]
    assert (
        filter_bank["output_topic"] == "agent.previous_action"
    ), "The filter bank must load the shared drag_control config."
    assert filter_bank == load_filter_bank_config(
        previous_action_dim=layout.n_cylinders
    ), "Both setups share one filter-bank config, sized to the action."


def test_env_configs_take_the_reset_values_from_the_config() -> None:
    """reset_settle_s, prop_baseline, and the step budget are arguments."""
    v0 = build_env_config_v0(
        training_run_name="run",
        max_episodes=2,
        max_steps_per_episode=7,
        prop_baseline=0.31,
        reset_settle_s=1.5,
        experiment_name="test",
        reset_sim=False,
    )
    stages = v0["reset_spec"]
    assert stages[0][1][1].data["values"] == [
        0.31,
        0.31,
        0.31,
    ], "The propeller baseline must come from the config."
    assert (
        stages[1][0][1].data["duration"] == 1.5
    ), "The settle duration must come from the config."
    assert (
        v0["max_steps_per_episode"] == 7
    ), "The step budget must come from the config."

    layout = build_motor_layout(
        prop_ids=[19],
        prop_speeds_rpm=[300.0],
        cylinder_ids=[1],
        cylinder_max_rpm=150.0,
    )
    v1 = build_env_config_v1(
        training_run_name="run",
        layout=layout,
        max_episodes=2,
        max_steps_per_episode=9,
        reset_settle_s=2.5,
        experiment_name="test",
        reset_sim=False,
    )
    assert (
        v1["reset_spec"][2][0][1].data["duration"] == 2.5
    ), "The settle duration must come from the config."
    assert (
        v1["max_steps_per_episode"] == 9
    ), "The step budget must come from the config."


_SETUP_NETWORKS = {"setup_v0": network_v0, "setup_v1": network_v1}


def _spawned_vision_config(
    network: Any, overrides: dict[str, Any]
) -> dict[str, Any]:
    """Compose the vision config as the environment spawns it.

    Args:
        network: The setup's network module (``Nodes``, ``Topics``).
        overrides: The experiment's ``vision`` section.

    Returns:
        The composed config plus the keys the environment injects at
        process spawn (name, command/info topics, run metadata).
    """
    config = load_vision_config(
        estimator="dis_jax",
        image_topic=network.Topics.VISION_IMAGES,
        flow_topic=network.Topics.VISION_FLOW,
        overrides=overrides,
    )
    injected = {
        "env_node_name": network.Nodes.ENV,
        "command_topic": network.Topics.VISION_CMD,
        "info_topic": network.Topics.INFO,
        "first_episode_number": 0,
        "run_start_time": 0.0,
        "name": network.Nodes.VISION,
    }
    config.update(injected)
    config[INJECTED_KEYS_KEY] = sorted(injected)
    return config


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_spawned_vision_config_passes_the_launcher_checks(setup: str) -> None:
    """The vision node's own validation accepts the shipped wiring.

    The launcher checks every *configured* stream topic against the node's
    declared publishers, independent of the ``publish`` flags, so the
    network config must declare the image topic even though the experiment
    publishes only flow -- and flipping ``vision.publish.image`` on must
    also pass without a network change.
    """
    network = _SETUP_NETWORKS[setup]
    section = _shipped_vision_section(setup)

    pubs = network.NETWORK_CONFIG.get_publishers_for_node(network.Nodes.VISION)
    assert network.Topics.VISION_IMAGES in pubs, (
        "The image topic must be a declared vision publisher; the node "
        "rejects any configured topic missing from its publisher list."
    )

    for image_on in (False, True):
        overrides = {
            **section,
            "publish": {**section["publish"], "image": image_on},
        }
        config = _spawned_vision_config(network, overrides)
        vision_input_checks(config, network.NETWORK_CONFIG)

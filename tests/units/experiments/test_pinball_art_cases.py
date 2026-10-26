"""Both ART cases must share the physical protocol and controller interface."""

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.drag_control.setup_v1.build_config import (
    build_env_config,
    build_motor_layout,
)
from experiments.drag_control.setup_v1.configs.agents import build_obs_specs
from experiments.drag_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.drag_control.shared.node_configs import load_vision_config


def config(case, *overrides):
    """Resolve the shared preset without starting the experiment."""
    with initialize_config_module(
        config_module="experiments.drag_control.setup_v1.configs",
        version_base=None,
    ):
        return OmegaConf.to_container(
            compose(
                config_name="config",
                overrides=[
                    "+experiment=pinball_drag_max",
                    f"art_case={case}",
                    "agent.dreamer_overrides.seed=2",
                    *overrides,
                ],
            ),
            resolve=True,
        )


def test_cases_change_only_estimator():
    """Changing libraries must preserve reward, actions, and training budget."""
    tunings, regions = config("tunings"), config("regions")
    assert tunings["agent"].pop("estimator") == "pinball_dis_art"
    assert regions["agent"].pop("estimator") == "pinball_roi_art"
    assert tunings == regions
    assert regions["mode"] == "drag_increase"
    assert regions["agent"]["max_episodes"] == 15
    assert regions["agent"]["load_model"] is None
    assert regions["agent"]["dreamer_overrides"]["seed"] == 2
    assert regions["max_steps_per_episode"] == 1800
    assert regions["cylinders"]["cylinder_ids"] == [3, 4, 5]
    assert regions["propellers"]["prop_ids"] == [8, 20]
    assert regions["propellers"]["prop_speeds_rpm"] == [-200, 200]
    assert regions["cylinder_max_rpm"] == 150


@pytest.mark.parametrize("case", ["tunings", "regions"])
def test_case_vision_composition(case):
    """Both libraries provide the same controller grid with frozen crops."""
    cfg = config(case)
    assert cfg["agent"]["flow"] is True
    node = load_vision_config(
        estimator=cfg["agent"]["estimator"],
        image_topic="vision.images",
        flow_topic="vision.flow",
        overrides=cfg["vision"],
    )
    assert (node["flow_input_height"], node["flow_input_width"]) == (896, 1028)
    assert (node["flow_height"], node["flow_width"]) == (16, 16)
    estimator = node["ff_estimator_config"]
    assert estimator["estimator"] == "art_of_piv"
    assert estimator["config"]["preprocess"][0]["target_height"] == 720
    assert all(
        "blur" not in step["name"] for step in estimator["config"]["preprocess"]
    )
    if case == "regions":
        assert estimator["config"]["independent_member_pairs"] is True
        assert estimator["config"]["use_temporal_propagation"] is False
        assert estimator["config"]["postprocess"][-1]["target_height"] == 256
        assert estimator["load_from"].endswith("/checkpoints/3000")
    else:
        assert not estimator["config"].get("independent_member_pairs", False)
        assert estimator["load_from"].endswith("/checkpoints/500")


def test_without_flow_preserves_other_observations_and_omits_vision():
    """The no-flow preset must omit vision from observations and runtime."""
    cfg = config("no_flow")
    assert cfg["agent"]["flow"] is False
    assert cfg["agent"]["phase_clock_hz"] == 30
    layout = build_motor_layout(
        prop_ids=cfg["propellers"]["prop_ids"],
        prop_speeds_rpm=cfg["propellers"]["prop_speeds_rpm"],
        cylinder_ids=cfg["cylinders"]["cylinder_ids"],
        cylinder_max_rpm=cfg["cylinder_max_rpm"],
    )
    processes = build_process_configs(
        agent_type=cfg["agent"]["type"],
        layout=layout,
        flow_field=cfg["agent"]["flow"],
        estimator=cfg["agent"]["estimator"],
        vision_overrides=cfg["vision"],
        max_episodes=cfg["agent"]["max_episodes"],
        max_steps_per_episode=cfg["max_steps_per_episode"],
        model_save_path="/tmp/no-flow-config-test/model",
        logdir="/tmp/no-flow-config-test/logs",
    )
    assert "vision" not in processes
    expected = {
        "torque.filtered": (1,),
        "motors.speed": (5,),
        "agent.previous_action": (3,),
    }
    wrapper = processes["agent0"]["config"]["env_wrapper_config"]
    assert wrapper["obs_shapes"] == expected
    assert set(build_obs_specs(False)["agent0"]) == set(expected)
    environment = build_env_config(
        training_run_name="no-flow-config-test",
        layout=layout,
        max_episodes=cfg["agent"]["max_episodes"],
        max_steps_per_episode=cfg["max_steps_per_episode"],
        reset_settle_s=cfg["reset_settle_s"],
        experiment_name="drag_control",
        reset_sim=False,
        vision_required="vision" in processes,
    )
    assert "vision" not in environment["command_topics"]
    reference = config("tunings")
    for key in (
        "mode",
        "cylinders",
        "propellers",
        "max_steps_per_episode",
        "reset_settle_s",
        "cylinder_max_rpm",
    ):
        assert cfg[key] == reference[key]
    assert cfg["agent"]["max_episodes"] == reference["agent"]["max_episodes"]

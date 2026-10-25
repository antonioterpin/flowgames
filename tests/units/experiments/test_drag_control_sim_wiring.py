"""Tests for the drag_control simulated water-channel wiring.

Sim runs host a water channel whose torque responds to the pushed motor
commands (the open-loop pattern): the torque node gets the sim-clean
config, the reset resets the simulation state between episodes, and the
``simulation``/``geometry`` sections compose from the shipped Hydra
configs. Unlike the open-loop sweeps, the torque reference is collected
on both backends -- the reward is reference-relative.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.drag_control.setup_v0.build_config import (
    build_env_config as build_env_config_v0,
)
from experiments.drag_control.setup_v0.process_configs import (
    build_process_configs as build_process_configs_v0,
)
from experiments.drag_control.setup_v1.build_config import (
    build_env_config as build_env_config_v1,
)
from experiments.drag_control.setup_v1.build_config import (
    fill_simulation_defaults,
)
from experiments.drag_control.setup_v1.process_configs import (
    build_process_configs as build_process_configs_v1,
)
from experiments.shared.motor_layout import build_motor_layout
from flowgames import settings


def _v0_env_config(reset_sim: bool) -> dict[str, Any]:
    """A v0 env config with test-sized episode values.

    Args:
        reset_sim: Whether a simulated water channel is live.

    Returns:
        The env config dict from the v0 factory.
    """
    return build_env_config_v0(
        training_run_name="run",
        max_episodes=1,
        max_steps_per_episode=1,
        prop_baseline=0.23,
        reset_settle_s=1.0,
        experiment_name="test",
        reset_sim=reset_sim,
    )


def _v1_env_config(reset_sim: bool) -> dict[str, Any]:
    """A v1 env config for the canonical one-cylinder layout.

    Args:
        reset_sim: Whether a simulated water channel is live.

    Returns:
        The env config dict from the v1 factory.
    """
    layout = build_motor_layout(
        prop_ids=[19],
        prop_speeds_rpm=[300.0],
        cylinder_ids=[1],
        cylinder_max_rpm=150.0,
    )
    return build_env_config_v1(
        training_run_name="run",
        layout=layout,
        max_episodes=1,
        max_steps_per_episode=1,
        reset_settle_s=1.0,
        experiment_name="test",
        reset_sim=reset_sim,
    )


@pytest.mark.parametrize("build", [_v0_env_config, _v1_env_config])
def test_sim_reset_resets_the_simulation_first(build: Any) -> None:
    """With a live channel the reset starts by clearing its state."""
    reset_spec = build(reset_sim=True)["reset_spec"]

    node, cmd = reset_spec[0][0]
    assert (node, cmd.command) == ("torque", "reset_simulation"), (
        "A sim reset must clear the law's state before the actuators "
        "move, or episode N+1 starts inside episode N's transient."
    )
    commands = [c.command for stage in reset_spec for _, c in stage]
    assert "data_collection" in commands, (
        "The torque reference must still be collected in sim: the "
        "reward is reference-relative and raises without it."
    )


@pytest.mark.parametrize("build", [_v0_env_config, _v1_env_config])
def test_hardware_reset_has_no_simulation_stage(build: Any) -> None:
    """Without a channel the reset carries no reset_simulation command.

    The torque node raises on ``reset_simulation`` against a hardware
    sensor, so the stage must follow the channel, not the config.
    """
    reset_spec = build(reset_sim=False)["reset_spec"]
    commands = [c.command for stage in reset_spec for _, c in stage]
    assert (
        "reset_simulation" not in commands
    ), "There is no simulation to reset without a live channel."
    assert (
        "data_collection" in commands
    ), "The torque reference is collected on both backends."


@pytest.mark.parametrize("setup", ["setup_v0", "setup_v1"])
def test_torque_node_gets_the_sim_clean_config(
    setup: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In sim the torque filters are the short-lag simulation chain.

    The raw hardware chain averages over 1000 samples of the 1 kHz
    stream; fed by the sim source it never primes, so `torque.filtered`
    stays silent and the reference collection times out.
    """
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    if setup == "setup_v0":
        configs = build_process_configs_v0(
            agent_type="dreamer",
            observations=frozenset({"torque.filtered"}),
            estimator="dis_jax",
            vision_overrides=None,
            max_episodes=1,
            max_steps_per_episode=1,
            model_save_path="/tmp/model",
            logdir="/tmp/logs",
        )
    else:
        configs = build_process_configs_v1(
            agent_type="dreamer",
            layout=build_motor_layout(
                prop_ids=[19],
                prop_speeds_rpm=[300.0],
                cylinder_ids=[1],
                cylinder_max_rpm=150.0,
            ),
            observations=frozenset({"torque.filtered"}),
            estimator="dis_jax",
            vision_overrides=None,
            max_episodes=1,
            max_steps_per_episode=1,
            model_save_path="/tmp/model",
            logdir="/tmp/logs",
        )

    torque = configs["torque"]["config"]
    windows = [
        f["parameters"]["window_size"]
        for f in torque["filter_configs"]
        if f["type"] == "AverageFilter"
    ]
    assert windows == [30], (
        "The sim torque chain must average over the sim stream's own "
        "scale, not the hardware kilohertz window."
    )
    assert torque["sim_config"] == {"sin_amplitude": 0.0}, (
        "The sim torque must carry no canned disturbance: the channel "
        "is the only torque source."
    )


def _composed(setup: str) -> dict[str, Any]:
    """Compose a setup's shipped config and resolve it to a plain dict.

    Args:
        setup: ``"setup_v0"`` or ``"setup_v1"``.

    Returns:
        The resolved run config.
    """
    with initialize_config_module(
        config_module=f"experiments.drag_control.{setup}.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


def test_v0_simulation_block_matches_the_open_loop_law() -> None:
    """v0 ships the factored law with the propellers at its neutral."""
    config = _composed("setup_v0")
    assert (
        config["simulation"]["law"] == "factored_drag"
    ), "v0 drives the factored law, as the open-loop v0 sweeps do."
    assert config["geometry"] == {
        "cylinders": ["cylinder"],
        "propellers": ["propellers"],
    }, "v0 geometry names the two actuator nodes for the law."
    assert (
        config["simulation"]["sim_params"]["freq_shift_neutral"]
        == config["prop_baseline"]
    ), (
        "The shipped prop baseline sits at the law's neutral, so the "
        "band is unshifted and the closed-form optimum is 3 Hz."
    )
    assert config["simulation"]["sim_params"]["actuator_key"] == "cylinder", (
        "Every law must read the cylinder: without the key a law falls "
        "back to whichever actuator pushed first, a per-reset race."
    )


def test_v1_geometry_follows_the_selected_presets() -> None:
    """v1 geometry interpolates the cylinders/propellers groups."""
    config = _composed("setup_v1")
    assert config["geometry"] == {
        "cylinders": config["cylinders"]["cylinder_ids"],
        "propellers": config["propellers"]["prop_ids"],
    }, "The geometry must follow the selected layout presets."
    assert (
        config["simulation"]["law"] == "wake_coupled_drag"
    ), "v1 drives the wake-coupled law, as the open-loop v1 sweeps do."
    assert (
        config["simulation"]["sim_params"]["freq_shift_neutral"] is None
    ), "A null neutral defers to the run-time derivation."


def test_fill_simulation_defaults_derives_the_neutral() -> None:
    """A null neutral becomes the props' signed-mean reset level.

    The signed mean is the law's own ``p`` (the mean propeller speed
    over ``prop_rpm_ref``), so the band sits unshifted at baseline.
    """
    config: dict[str, Any] = {
        "simulation": {
            "sim_params": {
                "prop_rpm_ref": 800.0,
                "freq_shift_neutral": None,
            }
        }
    }
    filled = fill_simulation_defaults(
        config, prop_speeds_rpm=[150.0, -150.0, 150.0]
    )
    assert filled["simulation"]["sim_params"][
        "freq_shift_neutral"
    ] == pytest.approx(0.0625), (
        "The neutral must equal the signed mean rpm / prop_rpm_ref (the "
        "law's p), so the band sits unshifted at the preset's baseline."
    )

    pinned: dict[str, Any] = {
        "simulation": {"sim_params": {"freq_shift_neutral": 0.5}}
    }
    assert fill_simulation_defaults(pinned, prop_speeds_rpm=[300.0])[
        "simulation"
    ]["sim_params"]["freq_shift_neutral"] == pytest.approx(
        0.5
    ), "An explicit neutral must be left alone."

"""Tests for the setup-v0 replay config template and section gating.

The shipped config declares both actuator groups with their fixed motor
identities and a null ``trajectory_path``; setting the path is what
enables a group, so the documented overrides work without Hydra's ``+``
prefix.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.replay.setup_v0.build_config import spec_from_section


def _composed(*overrides: str) -> dict[str, Any]:
    """The shipped replay config, resolved with the given overrides."""
    with initialize_config_module(
        config_module="experiments.replay.setup_v0.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict), "the replay config must be a mapping"
    return cast(dict[str, Any], resolved)


def test_documented_overrides_compose_without_a_plus_prefix() -> None:
    """The config's own example overrides are accepted as written."""
    resolved = _composed(
        "props.trajectory_path=trajectories/props.npz",
        "props.rate_hz=30.0",
        "props.motor_names=[prop_0,prop_1,prop_2]",
        "props.motor_ids=[0,1,2]",
        "motor.trajectory_path=trajectories/cyl.npz",
        "motor.rate_hz=30.0",
    )

    assert (
        resolved["props"]["trajectory_path"] == "trajectories/props.npz"
    ), "the props trajectory override must land on the declared key"
    assert (
        resolved["motor"]["rate_hz"] == 30.0
    ), "the motor rate override must land on the declared key"


def test_a_null_trajectory_disables_the_group() -> None:
    """An explicitly absent trajectory disables playback."""
    resolved = _composed(
        "props.trajectory_path=null", "motor.trajectory_path=null"
    )

    assert (
        spec_from_section(resolved["props"], expected_n=3, kind="props") is None
    ), "a group without a trajectory must not be replayed"
    assert (
        spec_from_section(resolved["motor"], expected_n=1, kind="motor") is None
    ), "a group without a trajectory must not be replayed"


def test_a_set_trajectory_enables_the_group_with_its_identities() -> None:
    """Setting the path yields a spec carrying the declared motors."""
    resolved = _composed(
        "props.trajectory_path=trajectories/props.npz",
        "props.rate_hz=30.0",
        "props.motor_names=[prop_0,prop_1,prop_2]",
        "props.motor_ids=[0,1,2]",
    )

    spec = spec_from_section(resolved["props"], expected_n=3, kind="props")

    assert spec is not None, "a set trajectory path must enable the group"
    assert spec.motor_names == (
        "prop_0",
        "prop_1",
        "prop_2",
    ), "the declared motor names must reach the spec"
    assert spec.motor_ids == (
        0,
        1,
        2,
    ), "the declared motor positions must reach the spec"
    assert spec.rate_hz == pytest.approx(
        30.0
    ), "the overridden rate must reach the spec"

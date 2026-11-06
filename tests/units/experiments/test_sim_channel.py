"""The open-loop setups' use of shared sim water-channel coupling.

Both setups start their per-trial server through ``maybe_start_channel`` and
take their torque-sensor configuration from ``experiments.shared``. These
tests pin the gating, env-var handshake, and setup_v1's sim-vs-hardware wiring
around it: the sim-clean
torque chain, the 0 torque reference, the ``reset_simulation`` reset step,
and the composition of the ``simulation`` block across config.yaml and the
teams presets.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any

import pytest
from omegaconf import OmegaConf

from experiments.open_loop_optimization.setup_v1 import base_configs as v1
from experiments.shared.composition import load_shared_config
from experiments.shared.sim_channel import (
    maybe_start_channel,
    resolve_sim_params,
    torque_sensor_config,
)
from flowgames import settings
from flowgames.sim_water_channel.rpc import ChannelStateClient

_V1_CONFIGS = pathlib.Path(v1.__file__).parent / "configs"
_SHARED_CFG_DIR = "src/experiments/shared/configs"


def _channel_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start from a clean, uncoupled sim-channel state.

    The env pair below registers a restore-to-absent even when the
    variable does not exist: a bare ``delenv(raising=False)`` records
    nothing then, so the ``FLOWGAMES_CHANNEL_RPC`` that
    ``maybe_start_channel`` exports would outlive the test -- and the
    settings-reload fixture of ``test_settings.py`` would resurrect the
    dead address into ``settings.CHANNEL_RPC``, failing every sim
    actuator test that runs later with a 10 s connect timeout each.
    """
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(settings, "CHANNEL_RPC", None)
    monkeypatch.setenv("FLOWGAMES_CHANNEL_RPC", "")
    monkeypatch.delenv("FLOWGAMES_CHANNEL_RPC")


# --- maybe_start_channel ---------------------------------------------------


def test_no_simulation_block_starts_no_channel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config without a ``simulation`` block runs uncoupled."""
    _channel_free(monkeypatch)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("n_episodes: 1\n")
    assert (
        maybe_start_channel(str(cfg)) is None
    ), "No simulation block must start no channel server."
    assert (
        settings.CHANNEL_RPC is None
    ), f"CHANNEL_RPC must stay unset, got {settings.CHANNEL_RPC}"


def test_hardware_starts_no_channel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On hardware the simulation block is ignored."""
    _channel_free(monkeypatch)
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("simulation:\n  law: wake_coupled_drag\n")
    assert (
        maybe_start_channel(str(cfg)) is None
    ), "On hardware the simulation block must be ignored."


def test_channel_serves_the_law_and_publishes_the_address(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sim trial gets a live channel server behind FLOWGAMES_CHANNEL_RPC."""
    _channel_free(monkeypatch)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "geometry:\n"
        "  cylinders: [1]\n"
        "  propellers: [19, 20]\n"
        "simulation:\n"
        "  law: wake_coupled_drag\n"
        "  sensor_topics: [torque]\n"
        "  sim_params:\n"
        "    actuator_key: motors\n"
    )
    server = maybe_start_channel(str(cfg))
    assert server is not None, "A sim trial must get a channel server."
    try:
        address = os.environ.get("FLOWGAMES_CHANNEL_RPC")
        assert address is not None, (
            "maybe_start_channel must export FLOWGAMES_CHANNEL_RPC for"
            " spawned subprocesses."
        )
        assert address == f"127.0.0.1:{server.port}", (
            "Spawned subprocesses find the channel through the env var,"
            f" got {address}"
        )
        assert settings.CHANNEL_RPC == address, (
            "In-process backends find the channel through settings,"
            f" got {settings.CHANNEL_RPC}"
        )
        client = ChannelStateClient(address)
        try:
            state = client.get_state()
        finally:
            client.close()
        assert (
            "torque" in state
        ), f"The channel must serve the torque sensor key, got {state}"
    finally:
        server.close()


def test_resolved_config_dict_starts_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resolved dictionary uses the same shared channel startup path."""
    _channel_free(monkeypatch)
    server = maybe_start_channel(
        {
            "geometry": {"cylinders": [1], "propellers": [19, 20]},
            "simulation": {
                "law": "wake_coupled_drag",
                "sensor_topics": ["torque"],
                "sim_params": {"actuator_key": "motors"},
            },
        }
    )
    assert (
        server is not None
    ), "A resolved simulation config must start a server."
    server.close()


def test_unknown_law_fails_fast(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typo'd law name raises instead of starting a dead channel."""
    _channel_free(monkeypatch)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("simulation:\n  law: no_such_law\n")
    with pytest.raises(ValueError, match="no_such_law"):
        maybe_start_channel(str(cfg))


def test_geometry_is_folded_into_sim_params() -> None:
    """The common geometry block reaches the law as the id lists."""
    params = resolve_sim_params(
        {"geometry": {"cylinders": [1, 2], "propellers": [19, 20]}},
        {"sim_params": {"freq_shift_neutral": 1.0}},
    )
    assert params["cylinder_ids"] == [
        1,
        2,
    ], f"geometry.cylinders must reach the law, got {params}"
    assert params["propeller_ids"] == [
        19,
        20,
    ], f"geometry.propellers must reach the law, got {params}"


def test_explicit_ids_win_over_the_geometry() -> None:
    """Explicit sim_params id lists override the geometry block."""
    params = resolve_sim_params(
        {"geometry": {"cylinders": [1, 2]}},
        {"sim_params": {"cylinder_ids": [2, 1]}},
    )
    assert params["cylinder_ids"] == [
        2,
        1,
    ], f"An explicit sim_params.cylinder_ids must win, got {params}"


def test_the_clock_block_contributes_nothing_to_sim_params() -> None:
    """The laws share the wall clock, so nothing is folded in from it.

    ``clock.time_scale`` used to be folded in here so a law could convert
    its wall timestamps to simulated seconds. It scaled the env clock and
    the laws but not the channel physics or its sensor publishers, so an
    accelerated run coarsened the physics rather than reproducing the
    real-time one. With one clock there is nothing to convert.
    """
    params = resolve_sim_params(
        {"clock": {"rate_hz": 30.0}},
        {"sim_params": {"cylinder_ids": [1]}},
    )
    assert params == {
        "cylinder_ids": [1]
    }, f"the clock block must contribute no sim_params, got {params}"


# --- torque_sensor_config --------------------------------------------------


def test_sim_torque_config_is_clean_and_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In sim the torque chain keeps the sign flip, drops lag and noise."""
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    cfg = torque_sensor_config(_SHARED_CFG_DIR)
    assert isinstance(
        cfg, dict
    ), f"In sim the config must be a resolved dict, got {type(cfg)}"
    kinds = [f["type"] for f in cfg["filter_configs"]]
    assert kinds == [
        "ScaleFilter",
        "AverageFilter",
    ], f"The sim chain keeps the sign flip and a short average, got {kinds}"
    window = cfg["filter_configs"][1]["parameters"]["window_size"]
    assert (
        window <= 60
    ), f"The sim average must not carry the ~33 s hardware lag, got {window}"
    assert cfg["sim_config"] == {"sin_amplitude": 0.0}, (
        "The sim disturbance must be silenced so the baseline is exactly 0,"
        f" got {cfg.get('sim_config')}"
    )


def test_hardware_torque_config_is_the_shared_yaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On hardware the shared config loads with its noise chain untouched."""
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", True)
    cfg = torque_sensor_config(_SHARED_CFG_DIR)
    assert isinstance(cfg, dict), "the helper must resolve a layered dict"
    assert (
        cfg["measure_hz"] == load_shared_config("torque_sensor")["measure_hz"]
    ), "Preserve the loaded device rate"
    assert (
        cfg["filter_configs"]
        == load_shared_config("torque_sensor")["filter_configs"]
    ), "hardware must keep the shared noise chain's window"
    assert (
        "sim_config" not in cfg or cfg["sim_config"] == {}
    ), "hardware must not gain the short-lag simulation variant"


# --- setup_v1 wiring around the channel ------------------------------------


def _v1_teams() -> list[Any]:
    """A minimal two-team spec resolved through v1's own parser."""
    return v1.teams_from_config(
        {
            "cyl": {
                "reward": "drag_reduction",
                "sine": {
                    "amp": 1.0,
                    "bias": 0.0,
                    "freq_hz": 1.0,
                    "max_rpm": 150.0,
                },
                "motors": [{"id": 1}],
            },
            "props": {
                "reward": "zero_reward",
                "sine": {
                    "amp": 0.0,
                    "bias": 1.0,
                    "freq_hz": 0.0,
                    "max_rpm": 800.0,
                },
                "motors": [{"id": 19}],
            },
        }
    )


def _reset_commands(env_config: dict[str, Any]) -> list[str]:
    """Flatten the reset spec into its command names, in order."""
    return [
        cmd.command for stage in env_config["reset_spec"] for _, cmd in stage
    ]


def test_v1_sim_uses_clean_torque_zero_reference_and_channel_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In sim v1 mirrors v0: clean torque, 0 reference, no calibration."""
    monkeypatch.setattr(v1, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    process_configs, env_config, _, reward_fns = v1.build_base_configs(
        _v1_teams()
    )
    torque_cfg = process_configs["torque"]["config"]
    assert isinstance(
        torque_cfg, dict
    ), f"Sim must resolve the sim-clean torque dict, got {torque_cfg}"
    reference = reward_fns["drag_reduction"]("team_cyl").keywords[
        "reference_key"
    ]
    assert reference is None, (
        "In sim the torque baseline is exactly 0, so the reward must use"
        f" the 0 reference, got {reference!r}"
    )
    commands = _reset_commands(env_config)
    assert (
        commands[0] == "reset_simulation"
    ), f"Sim resets must clear the channel state first, got {commands}"
    assert "data_collection" not in commands, (
        "The baseline calibration would idle on a quiet channel in sim,"
        f" got {commands}"
    )


def test_v1_hardware_keeps_the_calibrated_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On hardware v1 keeps the drifting-baseline calibration."""
    monkeypatch.setattr(v1, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", True)
    process_configs, env_config, _, reward_fns = v1.build_base_configs(
        _v1_teams()
    )
    torque_cfg = process_configs["torque"]["config"]
    assert isinstance(torque_cfg, dict), "the torque config must be resolved"
    assert (
        torque_cfg["filter_configs"]
        == load_shared_config("torque_sensor")["filter_configs"]
    ), "Hardware must keep the shared torque noise chain."
    reference = reward_fns["drag_reduction"]("team_cyl").keywords[
        "reference_key"
    ]
    assert (
        reference == v1.TORQUE_REFERENCE_KEY
    ), f"Hardware must calibrate the torque baseline, got {reference!r}"
    commands = _reset_commands(env_config)
    assert (
        commands[-1] == "data_collection"
    ), f"Hardware resets must end with the calibration, got {commands}"
    assert (
        "reset_simulation" not in commands
    ), f"There is no channel to reset on hardware, got {commands}"


# --- The geometry and simulation blocks compose across the presets ---------


def _config_yaml_sim_params() -> dict[str, Any]:
    """The ``simulation.sim_params`` block shipped in v1's config.yaml."""
    cfg = OmegaConf.to_container(
        OmegaConf.load(_V1_CONFIGS / "config.yaml"), resolve=False
    )
    assert isinstance(cfg, dict), "config.yaml must load as a mapping"
    return cfg["simulation"]["sim_params"]


@pytest.mark.parametrize(
    "preset",
    sorted((_V1_CONFIGS / "teams").glob("*.yaml")),
    ids=lambda p: p.stem,
)
def test_v1_presets_declare_a_consistent_geometry(
    preset: pathlib.Path,
) -> None:
    """Every preset's geometry is complete and collision-free.

    The common ``geometry`` block (cylinders in flow order, propellers)
    must cover exactly the preset's motors, each id a cylinder or a
    propeller. The preset's ``simulation.sim_params`` carries its
    propeller neutral; Hydra deep-merges that block with config.yaml's
    and ``_self_`` is listed last, so a key shipped in both would
    silently drop the preset's value.
    """
    loaded = OmegaConf.to_container(OmegaConf.load(preset), resolve=False)
    assert isinstance(loaded, dict), f"{preset.name} must load as a mapping"

    motor_ids = {
        motor["id"]
        for team in loaded["teams"].values()
        for motor in team["motors"]
    }
    geometry = loaded["geometry"]
    cylinders = set(geometry["cylinders"])
    propellers = set(geometry["propellers"])
    assert cylinders | propellers == motor_ids, (
        f"{preset.name}: the geometry must cover exactly the preset's"
        f" motors; teams={sorted(motor_ids)},"
        f" geometry={sorted(cylinders | propellers)}"
    )
    assert not cylinders & propellers, (
        f"{preset.name}: ids {sorted(cylinders & propellers)} are declared"
        " both cylinder and propeller."
    )

    sim_params = loaded["simulation"]["sim_params"]
    shared_keys = set(sim_params) & set(_config_yaml_sim_params())
    assert not shared_keys, (
        f"{preset.name}: keys {sorted(shared_keys)} collide with"
        " config.yaml's simulation block; _self_ wins the merge, so the"
        " preset value would be dropped silently."
    )
    assert "freq_shift_neutral" in sim_params, (
        f"{preset.name}: the propeller neutral matches the preset's reset"
        " level, so each preset must declare it."
    )

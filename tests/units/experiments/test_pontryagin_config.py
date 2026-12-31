"""Check the configuration passed to the PMP launcher by drag control."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_module

from experiments.drag_control.setup_v1 import run


def test_pontryagin_settings_reach_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit trajectory and RLS settings survive experiment composition."""
    with initialize_config_module(
        config_module="experiments.drag_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=pontryagin",
                "agent.max_episodes=3",
                "max_steps_per_episode=8",
                "agent.seed=17",
                "agent.initial_std=0.2",
                "agent.lr=0.03",
                "agent.std=0.04",
                "agent.s0=0.5",
                "agent.alpha=0.8",
                "agent.reward_augmentation=cumulative",
                "storage.enabled=false",
            ],
        )
    captured = {}
    monkeypatch.setattr(run, "attach_console", lambda: None)
    monkeypatch.setattr(run, "maybe_start_channel", lambda config: None)
    monkeypatch.setattr(
        run.HydraConfig,
        "get",
        lambda: SimpleNamespace(
            runtime=SimpleNamespace(output_dir=str(tmp_path))
        ),
    )
    monkeypatch.setattr(
        run, "run_flowgames_experiment", lambda **kw: captured.update(kw)
    )
    run.main.__wrapped__(cfg)

    process = captured["process_configs"]["agent0"]
    assert (
        process["launch_fn_name"] == "launch_pontryagin_agent"
    ), "The PMP preset must select its own launcher"
    assert (
        process["launch_fn_name"] in captured["launcher_fns"]
    ), "The configured launcher must be registered"
    expected = {
        "steps": 3,
        "u0": (8, 0.2),
        "seed": 17,
        "lr": 0.03,
        "std": 0.04,
        "s0": 0.5,
        "alpha": 0.8,
        "reward_augmentation": "cumulative",
        "model_save_path": str(tmp_path / "model"),
    }
    assert {
        key: process["config"][key] for key in expected
    } == expected, "The optimizer must receive the requested run settings"

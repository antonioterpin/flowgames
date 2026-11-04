"""Tests that experiment entry points leave the W&B handler to the env.

Both shared drivers -- ``run_flowgames_experiment`` (replay and friends) and
``run_trial`` (open-loop optimization) -- used to attach a ``WandBHandler`` of
their own to the ``flowgames`` scope before constructing the environment,
which attaches one too. Two handlers on one scope are two W&B runs receiving
every metric, in two different projects once ``FLOWGAMES_WANDB_PROJECT`` is
set; a single handler that skipped the drivers' run-identifying fields would
be just as wrong. So each driver must attach nothing and instead hand the env
its run identity and extras through ``env_config``.

The environment itself is faked out: these tests are about what the drivers
put in ``env_config`` and what they ask goggles for, not about running a node.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

import experiments.open_loop_optimization.shared.run_one as run_one_module
import experiments.shared.experiment_lifecycle as lifecycle_module
from experiments.open_loop_optimization.shared.run_one import (
    AgentServerConstants,
    run_trial,
)
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from tests.support.goggles_spy import GogglesSpy, spy_goggles


class _FakeEnv:
    """Stand-in for ``FlowGamesEnvironment`` that records its config."""

    configs: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, *, config: dict[str, Any], **_: Any) -> None:
        """Record the env config the driver assembled."""
        type(self).configs.append(config)

    def setup(self) -> None:
        """No-op: nothing is launched."""

    def wait_for_shutdown(self) -> bool:
        """Report a clean shutdown so the driver takes its success path."""
        return True

    def request_shutdown(self, **_: Any) -> None:
        """No-op: nothing is running."""


@pytest.fixture
def fake_env() -> type[_FakeEnv]:
    """A fresh ``_FakeEnv``, so recorded configs never leak between tests."""

    class _Fresh(_FakeEnv):
        configs: ClassVar[list[dict[str, Any]]] = []

    return _Fresh


def _spy(
    monkeypatch: pytest.MonkeyPatch, module: Any, fake_env: type[_FakeEnv]
) -> GogglesSpy:
    """Record the module's goggles calls and stub out the environment."""
    spy = spy_goggles(monkeypatch, module)
    monkeypatch.setattr(
        module.gg, "finish", lambda timeout=None, wait_for_host=True: None
    )
    monkeypatch.setattr(module, "FlowGamesEnvironment", fake_env)
    return spy


def test_run_flowgames_experiment_attaches_no_wandb_handler(
    monkeypatch: pytest.MonkeyPatch, fake_env: type[_FakeEnv]
) -> None:
    """The lifecycle driver hands its W&B fields to the env, attaching none."""
    spy = _spy(monkeypatch, lifecycle_module, fake_env)

    run_flowgames_experiment(
        experiment_name="replay_v1",
        training_run_name="replay_v1_20260804",
        network_config=MagicMock(),
        process_configs={},
        env_config={"env_node_name": "env"},
        launcher_fns={},
        reward_fns={},
        agents_config=MagicMock(),
        wandb_extras={"n_motors": 4},
        log_tag="replay_v1",
    )

    assert (
        spy.wandb == []
    ), f"The lifecycle driver must attach no W&B handler, got {spy.wandb}"
    config = fake_env.configs[0]
    assert config["experiment"] == "replay_v1", (
        "The driver must hand its experiment to the env, got"
        f" {config['experiment']}"
    )
    assert config["training_run_name"] == "replay_v1_20260804", (
        "The driver must hand its run name to the env, got"
        f" {config['training_run_name']}"
    )
    assert config["wandb_extras"] == {"n_motors": 4}, (
        "The driver must hand its extras to the env, got"
        f" {config['wandb_extras']}"
    )


def _trial_cfg(tmp_path: Path) -> str:
    """Write a one-team trial config and return its path."""
    path = tmp_path / "trial.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "teams": {"motor": {"reward": "resonance"}},
                "n_episodes": 1,
                "max_steps_per_episode": 5,
                "_trial_id": 7,
            }
        ),
        path,
    )
    return str(path)


def test_run_trial_attaches_no_wandb_handler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_env: type[_FakeEnv]
) -> None:
    """A trial hands its identity and swept params to the env, attaching none.

    The env config it assembles must carry the run identity the parent
    evaluator distinguishes trials by, plus the flattened team parameters
    that make a W&B run identifiable as its grid/optuna point.
    """
    spy = _spy(monkeypatch, run_one_module, fake_env)
    monkeypatch.setenv("FLOWGAMES_EXPERIMENT_TIMESTAMP", "20260804_120000")

    team = SimpleNamespace(name="motor", reward="resonance")
    base_env_config: dict[str, Any] = {"env_node_name": "env"}

    run_trial(
        cfg_path=_trial_cfg(tmp_path),
        experiment_name="open_loop_optimization",
        run_name_prefix="olo",
        network_config=MagicMock(),
        agent_server=AgentServerConstants(
            env_agent_rpc_port=2222,
            env_agent_server_name="olo",
            sync_actions=True,
            sync_obs=True,
        ),
        build_base_configs=lambda _teams: (
            {},
            base_env_config,
            {},
            {"resonance": lambda _aid: (lambda _state: 0.0)},
        ),
        teams_from_config=lambda _cfg: [team],
        team_agent_id=lambda name: f"{name}_agent",
        reward_topics={"resonance": []},
        extra_wandb_config={"solver": "grid"},
    )

    assert (
        spy.wandb == []
    ), f"A trial must attach no W&B handler, got {spy.wandb}"
    config = fake_env.configs[0]
    assert config["experiment"] == "open_loop_optimization", (
        "A trial must hand its experiment to the env, got"
        f" {config['experiment']}"
    )
    assert (
        config["training_run_name"] == "olo_trial7_20260804_120000"
    ), f"Got {config['training_run_name']!r}"
    assert config["wandb_extras"] == {
        "trial_id": 7,
        "teams.motor.reward": "resonance",
        "solver": "grid",
    }, (
        "A trial must hand its swept params to the env, got"
        f" {config['wandb_extras']}"
    )

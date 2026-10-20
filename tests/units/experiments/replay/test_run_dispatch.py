"""The replay entry points dispatch through the isolated runner.

Replay used to build its environment in the entry-point process; it now
runs in a detached child reaped by the shared isolated dispatcher, so
an interrupted replay can never orphan its component tree. These tests
pin the dispatch wiring: the right ``run_one`` module, and a
SIGTERM-to-SIGKILL grace long enough for the child's real teardown
(120 s per-process joins, W&B sync) -- a short grace would SIGKILL a
healthy exit and leave hardware in its last commanded state.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from omegaconf import DictConfig, OmegaConf

import experiments.replay.setup_v0.run as run_v0
import experiments.replay.setup_v0.run_one as run_one_v0
import experiments.replay.setup_v1.run as run_v1
import experiments.replay.setup_v1.run_one as run_one_v1

# The environment joins each component process with a 120 s budget on
# shutdown; a dispatcher grace below that truncates a healthy teardown.
_MIN_TEARDOWN_GRACE_S = 120.0


@pytest.mark.parametrize(
    ("dispatcher", "expected_module"),
    [
        (run_v0, "experiments.replay.setup_v0.run_one"),
        (run_v1, "experiments.replay.setup_v1.run_one"),
    ],
    ids=["setup_v0", "setup_v1"],
)
def test_dispatch_runs_the_child_isolated_with_a_teardown_grace(
    monkeypatch: pytest.MonkeyPatch,
    dispatcher: ModuleType,
    expected_module: str,
) -> None:
    """Each setup dispatches its run_one with a teardown-sized grace."""
    calls: list[dict[str, object]] = []

    def _record(cfg: DictConfig, **kwargs: object) -> None:
        calls.append({"cfg": cfg, **kwargs})

    monkeypatch.setattr(dispatcher, "run_resolved_config", _record)
    cfg = OmegaConf.create({"n_episodes": 1})

    dispatcher.dispatch(cfg)

    assert len(calls) == 1, "dispatch must hand off exactly one child run"
    call = calls[0]
    assert call["cfg"] is cfg, "the composed config must reach the child"
    assert (
        call["run_one_module"] == expected_module
    ), "the dispatcher must target its own setup's run_one module"
    grace = call["grace_s"]
    assert isinstance(grace, float), "the grace must be a float of seconds"
    assert grace >= _MIN_TEARDOWN_GRACE_S, (
        "the grace must cover the env's 120s per-process shutdown joins, "
        f"got {grace}"
    )


def test_v0_run_one_wires_the_config_into_run_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The v0 child parses the specs and forwards them to run_replay."""
    seen: dict[str, object] = {}
    built = ({}, {}, {}, {}, {"agent": "reward"})

    monkeypatch.setattr(run_one_v0, "build_configs", lambda **kwargs: built)
    monkeypatch.setattr(
        run_one_v0, "run_replay", lambda **kwargs: seen.update(kwargs)
    )

    run_one_v0.run_from_config(OmegaConf.create({"n_episodes": 2}))

    assert (
        seen["experiment_name"] == "replay_v0"
    ), "the child must run under its setup's experiment name"
    assert seen["game"] == {
        "agent": "reward"
    }, "the built game mapping must reach run_replay"
    assert seen["wandb_extras"] == {
        "has_prop": False,
        "has_motor": False,
        "prop_agent": run_one_v0.PROP_AGENT_ID,
        "motor_agent": run_one_v0.MOTOR_AGENT_ID,
    }, "absent spec sections must be recorded as absent, not fail"


def test_v1_run_one_wires_the_config_into_run_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The v1 child resolves the motor spec and forwards it."""
    seen: dict[str, object] = {}
    built = ({}, {}, {}, {}, {"agent": "reward"})
    resolved: list[dict[str, object]] = []

    class _Layout:
        n_motors = 2
        motor_ids = (19, 20)

    class _Spec:
        layout = _Layout()
        rate_hz = 30.0
        on_exhausted = "stop"

    def _resolve_spec(**kwargs: object) -> _Spec:
        resolved.append(kwargs)
        return _Spec()

    monkeypatch.setattr(run_one_v1, "resolve_spec", _resolve_spec)
    monkeypatch.setattr(run_one_v1, "build_configs", lambda **kwargs: built)
    monkeypatch.setattr(
        run_one_v1, "run_replay", lambda **kwargs: seen.update(kwargs)
    )

    run_one_v1.run_from_config(
        OmegaConf.create(
            {
                "spec": {
                    "motors": [{"id": 19}, {"id": 20}],
                    "trajectory_path": "trajectories/run.csv",
                    "rate_hz": 30.0,
                },
                "n_episodes": 1,
            }
        )
    )

    assert resolved == [
        {
            "motors": [{"id": 19}, {"id": 20}],
            "trajectory_path": "trajectories/run.csv",
            "rate_hz": 30.0,
            "on_exhausted": "stop",
        }
    ], "the spec section must reach resolve_spec with its defaults"
    assert (
        seen["experiment_name"] == "replay_v1"
    ), "the child must run under its setup's experiment name"
    wandb_extras = seen["wandb_extras"]
    assert isinstance(
        wandb_extras, dict
    ), "run_replay must receive a W&B extras mapping"
    assert wandb_extras["motor_ids"] == [
        19,
        20,
    ], "the resolved layout must be recorded in the W&B extras"

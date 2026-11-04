"""Tests for the FlowGames-side Dreamer runner and submodule wiring.

The runner layers the FlowGames overlay blocks over the fork's defaults,
applies the launcher's overrides, and wraps the FlowGames Gym environment
for Dreamer; ``paths`` makes the submodule importable and explains how to
fetch it when it is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import elements
import gym
import numpy as np
import pytest

from experiments.shared.agents.dreamer import paths, runner


def _config(**config_dict: Any) -> elements.Config:
    """Resolve a Dreamer config for a minimal launcher config.

    Args:
        **config_dict: Launcher config keys overriding the defaults used
            here (``dreamer_configs`` and a ``logdir`` template).

    Returns:
        The resolved Dreamer config.
    """
    return runner.build_config(
        {
            "dreamer_configs": ["flowgames", "size25m"],
            "logdir": "/tmp/dreamer/{timestamp}",
            **config_dict,
        }
    )


def test_submodule_is_importable_from_its_root() -> None:
    """The fork's root is on ``sys.path`` and holds both packages."""
    root = paths.ensure_importable()
    assert root == paths.DREAMERV3_ROOT, "The default root is the submodule"
    assert str(root) in sys.path, "The fork's root must be importable"
    assert (
        root / "dreamerv3" / "configs.yaml"
    ).is_file(), (
        "The fork's config file is the base of every FlowGames Dreamer run"
    )
    assert (
        root / "FORK.md"
    ).is_file(), "The pinned fork documents its changes relative to upstream"


def test_missing_submodule_explains_how_to_fetch_it(tmp_path: Path) -> None:
    """An empty mount point fails with the command that populates it."""
    with pytest.raises(RuntimeError, match="git submodule update --init"):
        paths.ensure_importable(tmp_path / "dreamerv3")
    assert (
        str(tmp_path / "dreamerv3") not in sys.path
    ), "A missing checkout must not be added to sys.path"


def test_flowgames_block_layers_over_fork_defaults() -> None:
    """The default selection yields the FlowGames task on a 25M model."""
    config = _config()
    assert config.task == "flowgames", "The overlay selects the task"
    assert config.script == "parallel", "FlowGames runs the parallel script"
    assert config.seed == 3, "The overlay pins the seed the runs used"
    assert list(config.jax.policy_devices) == [
        0
    ], "Policy inference uses logical device 0"
    assert list(config.jax.train_devices) == [
        1
    ], "Training uses its configured separate logical device"
    assert list(config.agent.enc.simple.mults) == [
        2,
        3,
    ], "The flow grid uses two conv stages"
    assert (
        config.agent.dyn.rssm.deter == 3072
    ), "size25m from the fork's configs.yaml must apply after flowgames"
    assert (
        config.run.save_every == 0
    ), "Checkpoints are an on-reset activity, not a wall-clock timer"
    assert (
        config.run.save_on_episode
    ), "The actor requests checkpoints at episode boundaries"
    assert (
        config.jax.policy_sync_mode == "immediate"
    ), "The default policy sync is upstream's unless a run selects another"
    assert not config.jax.verbose, "Dreamer's init chatter stays off console"
    assert "{timestamp}" not in config.logdir, "The logdir template resolves"


def test_every_overlay_block_applies_to_the_fork_defaults() -> None:
    """Each overlay block names only keys the pinned fork declares."""
    overlay = runner._load_yaml(runner.OVERLAY_CONFIG_PATH)
    assert "flowgames" in overlay, "The overlay ships the FlowGames task"
    assert (
        "policy_sync_episode" in overlay
    ), "The overlay ships the episode-sync block"
    for name in overlay:
        config = _config(dreamer_configs=[name])
        assert config is not None, f"Overlay block {name!r} must apply"


def test_policy_sync_block_and_overrides_reach_the_config() -> None:
    """Sync at episode ends via a block, or every N steps via overrides."""
    config = _config(dreamer_configs=["flowgames", "policy_sync_episode"])
    assert (
        config.jax.policy_sync_mode == "episode"
    ), "The policy_sync_episode block selects episode-boundary sync"
    config = _config(
        dreamer_overrides={
            "jax.policy_sync_mode": "steps",
            "jax.policy_sync_steps": 50,
        }
    )
    assert (
        config.jax.policy_sync_mode == "steps"
    ), "Dotted overrides select the steps schedule"
    assert (
        config.jax.policy_sync_steps == 50
    ), "Overrides apply after the blocks"
    config = _config(dreamer_overrides={"jax": {"policy_sync_mode": "episode"}})
    assert (
        config.jax.policy_sync_mode == "episode"
    ), "Nested override dicts (the Hydra CLI form) apply too"


def test_launcher_run_overrides_apply() -> None:
    """``steps``, ``save_every``, and ``from_checkpoint`` land under run."""
    config = _config(
        steps=1200, save_every=0, from_checkpoint="/runs/prev/ckpt/agent"
    )
    assert config.run.steps == 1200, "steps bounds the run"
    assert config.run.save_every == 0, "save_every reaches the run config"
    assert (
        config.run.from_checkpoint == "/runs/prev/ckpt/agent"
    ), "from_checkpoint selects the checkpoint to resume from"
    assert config.run.from_checkpoint_regex == "", (
        "The fork declares the regex the learner passes to agent.load, so a "
        "resume does not fail on a missing key"
    )


@pytest.mark.parametrize(
    ("dreamer_configs", "message"),
    [
        (["flowgames", "no_such_block"], "neither in"),
        (["defaults", "flowgames"], "applied automatically"),
    ],
)
def test_unknown_or_reserved_blocks_fail_fast(
    dreamer_configs: list[str], message: str
) -> None:
    """A typo in the selection is an error, not a silent default."""
    with pytest.raises(ValueError, match=message):
        _config(dreamer_configs=dreamer_configs)


def test_unknown_override_key_fails_fast() -> None:
    """A key the fork does not declare cannot be overridden."""
    with pytest.raises(KeyError):
        _config(dreamer_overrides={"jax.no_such_option": 1})


class _FakeFlowGamesEnv(gym.Env):
    """Gym env with dotted FlowGames topic keys and the FlowGames API."""

    observation_space = gym.spaces.Dict(  # type: ignore
        {
            "torque.filtered": gym.spaces.Box(-1, 1, (1,), np.float32),  # type: ignore
            "agent.previous_action": gym.spaces.Box(  # type: ignore
                -1, 1, (1,), np.float32
            ),
        }
    )
    action_space = gym.spaces.Dict(  # type: ignore
        {"motor.action": gym.spaces.Box(-2, 2, (1,), np.float32)}  # type: ignore
    )

    def __init__(self) -> None:
        """Record the actions the environment receives."""
        self.received: list[dict[str, Any]] = []

    def _obs(self) -> dict[str, np.ndarray]:
        """Return a zero observation keyed by topic names."""
        return {
            key: np.zeros(space.shape, space.dtype)
            for key, space in self.observation_space.spaces.items()  # type: ignore
        }

    def reset(self, **kwargs: Any) -> tuple[dict, dict]:
        """Return the initial observation and an empty info dict."""
        del kwargs
        return self._obs(), {}

    def step(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, action: dict[str, Any]
    ) -> tuple[dict, float, bool, dict]:
        """Record the action and return a FlowGames-style 4-tuple.

        The 4-tuple intentionally mirrors ``FlowGamesGymEnv.step`` rather
        than ``gym.Env.step``'s 5-tuple.
        """
        self.received.append(action)
        return self._obs(), 0.0, False, {}


def test_make_env_wraps_flowgames_for_dreamer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The env factory sanitizes keys, adds reset, and normalizes actions."""
    raw = _FakeFlowGamesEnv()
    monkeypatch.setattr(runner, "make_flowgames_env", lambda *args: raw)
    config = _config()
    env = runner.make_env(config, {}, None, None, 0)  # type: ignore

    assert {"torque_filtered", "agent_previous_action"} <= set(
        env.obs_space
    ), "Dotted topic names must not cross into Dreamer"
    assert set(env.act_space) == {
        "motor_action",
        "reset",
    }, "Dreamer sees the sanitized action plus its own reset flag"
    assert (
        env.act_space["motor_action"].low == -1
    ), "Continuous actions are normalized for the policy"
    act = {k: v.sample() for k, v in env.act_space.items()}
    first = env.step({**act, "reset": True})
    assert first["is_first"], "A reset yields the episode's first observation"
    env.step({**act, "reset": False})
    assert raw.received, "FlowGames must receive the stepped action"
    assert set(raw.received[-1]) == {
        "motor.action"
    }, "FlowGames receives its topic name and no Dreamer-only keys"
    assert (
        abs(float(raw.received[-1]["motor.action"][0])) <= 2
    ), "Actions are mapped back into the FlowGames action range"


def test_checkpoint_paths_resolve_to_the_latest_save(tmp_path: Path) -> None:
    """A ckpt, ckpt/agent or save-folder path loads the latest complete save."""
    save = tmp_path / "ckpt" / "agent" / "20261026T180000-1800"
    save.mkdir(parents=True)
    (save / "done").touch()
    (save / "agent.pkl").touch()
    (tmp_path / "ckpt" / "agent" / "latest").write_text(save.name)
    for path in (tmp_path / "ckpt", tmp_path / "ckpt" / "agent", save):
        assert runner.resolve_checkpoint(str(path)) == str(
            save
        ), f"{path} must resolve to the latest complete save."
    with pytest.raises(FileNotFoundError, match="No complete"):
        runner.resolve_checkpoint(str(tmp_path))


def test_checkpoint_marker_without_agent_is_rejected(tmp_path: Path) -> None:
    """A completion marker alone cannot provide policy parameters."""
    (tmp_path / "done").touch()
    with pytest.raises(FileNotFoundError, match="No complete"):
        runner.resolve_checkpoint(str(tmp_path))


@pytest.mark.parametrize("outcome", ["return", "run_done", "error"])
def test_evaluation_flushes_pending_scores_on_every_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
) -> None:
    """Finite completion and errors both flush the last collected score."""
    (tmp_path / "done").touch()
    (tmp_path / "agent.pkl").touch()
    config = _config(from_checkpoint=str(tmp_path))
    written = []
    logger = elements.Logger(elements.Counter(), [written.extend])
    monkeypatch.setattr(runner, "make_logger", lambda _: logger)

    def evaluate(_agent, _env, make_logger, _args):
        active = make_logger()
        active.add({"score": -42.0}, prefix="episode")
        if outcome == "run_done":
            raise runner.FlowGamesRunDoneError("complete")
        if outcome == "error":
            raise RuntimeError("evaluation failed")

    monkeypatch.setattr(runner.embodied.run, "eval_only", evaluate)
    if outcome == "error":
        with pytest.raises(RuntimeError, match="evaluation failed"):
            runner._evaluate(config, config.run, lambda _: None)
    else:
        runner._evaluate(config, config.run, lambda _: None)
    assert (
        len(written) == 1
    ), "Every exit must flush the buffered episode score."
    assert written[0][1] == "episode/score", "The final score must be retained."

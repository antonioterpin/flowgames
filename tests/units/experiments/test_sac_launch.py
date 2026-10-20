"""Tests for the SAC launcher: replay persistence, resume, and evaluation.

The launcher runs against a fake physical environment; SB3's real ``SAC``
does the saving and loading so the round trip exercises its archive and
replay-buffer formats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import pytest

from tests.support.optional_dependencies import require_stable_baselines3

require_stable_baselines3()

from stable_baselines3 import SAC

from experiments.shared.agents.sac import launch as sac_launch
from experiments.shared.agents.sac.launch import (
    launch_sac_agent,
    replay_buffer_path,
)
from experiments.shared.agents.sb3 import evaluate_saved_model
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class _FiniteEnv(gymnasium.Env):
    """Fixed-length episodes; the reset after the last one ends the run."""

    observation_space = gymnasium.spaces.Box(-10.0, 10.0, (1,), np.float32)
    action_space = gymnasium.spaces.Box(-2.0, 2.0, (1,), np.float32)

    def __init__(self, *, episodes: int, steps: int) -> None:
        """Configure the run length.

        Args:
            episodes: Episodes before the run-over signal.
            steps: Transitions per episode.
        """
        self.episodes = episodes
        self.steps_per_episode = steps
        self.episode = 0
        self.steps = 0
        self.actions: list[np.ndarray] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start the next episode or raise the run-over signal."""
        del options
        super().reset(seed=seed)
        if self.episode >= self.episodes:
            raise FlowGamesRunDoneError("done")
        self.steps = 0
        return np.array([-float(self.episode)], np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Pay a unit reward and terminate at the episode length."""
        self.actions.append(np.array(action, copy=True))
        self.steps += 1
        done = self.steps == self.steps_per_episode
        if done:
            self.episode += 1
        observation = np.array(
            [10 * self.episode + self.steps], dtype=np.float32
        )
        return observation, 1.0, done, False, {}


def _config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    """Build a launcher config for a two-transition run.

    Args:
        tmp_path: Directory holding the run's model and replay files.
        **overrides: Keys overriding the defaults below.

    Returns:
        The launcher config dict.
    """
    config: dict[str, Any] = {
        "env_wrapper_config": {
            "action_descriptions": {"motor.action": {"size": 1}},
        },
        "total_timesteps": 2,
        "policy": "MlpPolicy",
        "model_save_path": str(tmp_path / "model"),
        "learning_starts": 0,
        "batch_size": 2,
        "gradient_steps": 0,
        "buffer_size": 50,
        "train_freq": (1, "episode"),
    }
    config.update(overrides)
    return config


@pytest.fixture
def launched_env(monkeypatch: pytest.MonkeyPatch) -> list[_FiniteEnv]:
    """Route the launcher's environment factory to fresh fake environments.

    Args:
        monkeypatch: Fixture replacing the factory and the signal hook.

    Returns:
        The environments created, in launch order.
    """
    created: list[_FiniteEnv] = []

    def make_env(*args: Any) -> _FiniteEnv:
        del args
        env = _FiniteEnv(episodes=1, steps=2)
        created.append(env)
        return env

    monkeypatch.setattr(sac_launch, "make_env", make_env)
    # The launcher ignores SIGINT for the agent process; not in this one.
    monkeypatch.setattr(sac_launch.signal, "signal", lambda *args: None)
    return created


@pytest.mark.parametrize(
    ("model_path", "expected"),
    [
        ("/runs/x/model", "/runs/x/model_replay_buffer.pkl"),
        ("/runs/x/model_latest", "/runs/x/model_replay_buffer.pkl"),
        ("/runs/x/model_latest.zip", "/runs/x/model_replay_buffer.pkl"),
        ("/runs/x/model_best.zip", "/runs/x/model_replay_buffer.pkl"),
        ("/runs/x/custom.zip", "/runs/x/custom_replay_buffer.pkl"),
    ],
)
def test_replay_buffer_path_is_shared_by_a_run(
    model_path: str, expected: str
) -> None:
    """The latest and best snapshots resolve to the run's single buffer."""
    assert (
        replay_buffer_path(model_path) == expected
    ), "The replay file must follow the run, not the snapshot suffix"


def test_run_persists_replay_and_a_resume_restores_it(
    tmp_path: Path, launched_env: list[_FiniteEnv]
) -> None:
    """A resume continues the replay history and SB3's counters."""
    launch_sac_agent(_config(tmp_path), None, None)  # type: ignore[arg-type]
    buffer_file = tmp_path / "model_replay_buffer.pkl"
    assert (
        tmp_path / "model_latest.zip"
    ).is_file(), "The run must leave its latest model archive"
    assert buffer_file.is_file(), "The run must persist its replay buffer"

    launch_sac_agent(
        _config(tmp_path, model_load_path=str(tmp_path / "model_best.zip")),
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
    )
    resumed = SAC.load(str(tmp_path / "model_latest.zip"), device="cpu")
    resumed.load_replay_buffer(buffer_file)
    assert (
        resumed.replay_buffer is not None
    ), "The resumed run must restore its replay buffer"
    assert (
        resumed.replay_buffer.pos == 4
    ), "The resumed run must add its transitions to the restored replay"
    assert (
        resumed.num_timesteps == 4
    ), "A resume with replay must continue SB3's timestep counter"
    assert len(launched_env) == 2, "Each launch drives its own environment"


def test_resume_without_a_replay_file_starts_counters_afresh(
    tmp_path: Path, launched_env: list[_FiniteEnv]
) -> None:
    """Without a buffer to continue, SB3's fresh-run semantics apply."""
    launch_sac_agent(_config(tmp_path), None, None)  # type: ignore[arg-type]
    (tmp_path / "model_replay_buffer.pkl").unlink()

    launch_sac_agent(
        _config(tmp_path, model_load_path=str(tmp_path / "model_latest.zip")),
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
    )
    resumed = SAC.load(str(tmp_path / "model_latest.zip"), device="cpu")
    assert (
        resumed.num_timesteps == 2
    ), "A resume without replay history restarts the timestep counter"
    assert (
        tmp_path / "model_replay_buffer.pkl"
    ).is_file(), "The resumed run persists its own replay buffer"
    del launched_env


def test_eval_only_runs_the_saved_policy_without_training(
    tmp_path: Path,
    launched_env: list[_FiniteEnv],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``eval_only`` dispatches to the shared evaluator and never trains."""
    launch_sac_agent(_config(tmp_path), None, None)  # type: ignore[arg-type]
    calls: list[tuple[str, type[Any], str]] = []
    monkeypatch.setattr(
        sac_launch,
        "evaluate_saved_model",
        lambda load_path, env, *, algorithm, log_name: calls.append(
            (load_path, algorithm, log_name)
        ),
    )
    load_path = str(tmp_path / "model_best.zip")
    launch_sac_agent(
        _config(tmp_path, model_load_path=load_path, eval_only=True),
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
    )
    assert calls == [
        (load_path, SAC, "sac_eval")
    ], "Evaluation must load the SAC archive through the shared evaluator"
    assert not launched_env[
        -1
    ].actions, (
        "The evaluator owns the rollout; the launcher must not step itself"
    )

    with pytest.raises(ValueError, match=r"set agent\.load_model"):
        launch_sac_agent(
            _config(tmp_path, eval_only=True),
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
        )


def test_evaluator_reports_each_episode_until_the_run_ends(
    tmp_path: Path,
) -> None:
    """The shared evaluator rolls deterministic episodes to the run-over."""
    model = SAC("MlpPolicy", _FiniteEnv(episodes=1, steps=1), buffer_size=10)
    model.save(str(tmp_path / "model_latest"))
    env = _FiniteEnv(episodes=3, steps=4)

    means = evaluate_saved_model(
        str(tmp_path / "model_latest.zip"),
        env,
        algorithm=SAC,
        log_name="sac_eval",
    )
    assert means == [
        1.0,
        1.0,
        1.0,
    ], "One mean per-step reward per completed episode, then the run ends"
    assert (
        len(env.actions) == 12
    ), "Every step of every episode must be driven by the saved policy"
    replay = _FiniteEnv(episodes=3, steps=4)
    evaluate_saved_model(
        str(tmp_path / "model_latest.zip"),
        replay,
        algorithm=SAC,
        log_name="sac_eval",
    )
    assert all(
        np.array_equal(first, second)
        for first, second in zip(env.actions, replay.actions, strict=True)
    ), "Deterministic evaluation must replay the same actions on the same run"

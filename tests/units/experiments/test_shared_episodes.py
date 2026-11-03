"""Shared playback timing and measurement-window behavior."""

from itertools import count
from unittest.mock import MagicMock

from experiments.shared.episodes import run_episode


def test_first_command_starts_at_zero_and_terminal_sample_is_excluded() -> None:
    """Setup time must not skip the trajectory's first command."""
    env = MagicMock()
    observation = {"measurement": 7.0}
    env.step.side_effect = [
        (observation, 0.0, False, False, {}),
        (observation, 0.0, True, False, {}),
    ]
    policy = MagicMock(return_value={"action": [0.5]})
    ticks = count(start=10, step=10)
    window = run_episode(
        env, policy, window_steps=1, clock=lambda: float(next(ticks))
    )
    assert policy.call_args_list[0].args == (0, 0.0), "Playback starts at t=0"
    assert window.observations == [
        observation
    ], "Terminal repetition is excluded"
    assert len(window.timestamps) == 1, "One real measurement timestamp"
    assert window.start_s < window.end_s, "The window retains its time interval"

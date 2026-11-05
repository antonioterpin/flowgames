"""Per-topic elapsed ages match cached values and remain optional."""

from flowgames.agents.types import AgentConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import FlowGamesEnvironmentState


def test_observation_ages_follow_values_and_are_opt_in(monkeypatch) -> None:
    """Ages track each cached value, independently of observation polling."""
    monkeypatch.setattr("time.perf_counter", lambda: 10.0)
    config = AgentConfig(
        obs_spec=[
            {"topic": "fast", "include_age": True},
            {"topic": "slow", "include_age": False},
            {"topic": "missing", "include_age": True},
        ]
    )
    state = FlowGamesEnvironmentState(agents={})
    state = state.update_latest_measure("fast", 3)
    state = state.update_latest_measure("slow", 7)
    env = FlowGamesEnvironment.__new__(FlowGamesEnvironment)
    monkeypatch.setattr("time.perf_counter", lambda: 12.0)
    obs = env._assemble_obs("A", config, state, strict=False)
    assert obs == {
        "fast": 3,
        "slow": 7,
        "fast_age_s": 2.0,
    }, "Only available topics with a true flag receive scalar ages"
    newer = state.update_latest_measure("fast", 5)
    assert (
        env._assemble_obs("A", config, newer, strict=False)["fast_age_s"] == 0.0
    ), "A new value resets its age"
    assert (
        env._assemble_obs("A", config, state, strict=False)["fast_age_s"] == 2.0
    ), "Old snapshots must retain matching timestamps"

"""Search records preserve selected measured forces, rewards and controls."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from experiments.multielementwing_control.setup_v1 import search
from experiments.multielementwing_control.setup_v1.configs.agents import Agents
from experiments.multielementwing_control.setup_v1.configs.network import Topics
from experiments.multielementwing_control.setup_v1.run import build_run
from experiments.open_loop_optimization.shared.solvers._io import read_trials
from flowgames.actuation.multielementwing.feedback import FEEDBACK_NAMES
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState

pytestmark = pytest.mark.usefixtures("trial_storage")


class _MeasuredEnv:
    """Deliver distinct per-wing forces through the configured observation."""

    def __init__(
        self, run: dict, invalid: bool, refusal: str | None = None
    ) -> None:
        config = run["agents_config"].agents[Agents.AGENT_0]
        self.observe = config.obs_filters[Topics.FEEDBACK]
        self.reward = run["reward_fns"][config.reward_fn]
        self.invalid = invalid
        self.refusal = refusal
        self.resets: list[dict] = []
        self.actions: list[dict] = []
        self.finished = False
        self.closed = False

    def _sample(self) -> tuple[dict, float]:
        sample = np.zeros(25)
        sample[12:20] = [2, 1, 8, 2, 10, 4, 100, 20]
        if self.refusal and len(self.resets) == 2:
            sample[FEEDBACK_NAMES.index(self.refusal)] = 1
        if self.invalid and self.step_count == 1:
            sample[FEEDBACK_NAMES.index("adc_error")] = 1
        self.state = self.state.update_latest_measure(Topics.FEEDBACK, sample)
        reward = self.reward(self.state)
        self.state = self.state.update_agent(
            Agents.AGENT_0, observation={"ready": True}
        )
        return {Topics.FEEDBACK: self.observe(sample)}, reward

    def reset(self, *, options: dict) -> tuple[dict, dict]:
        self.resets.append(options)
        self.step_count = 0
        self.state = FlowGamesEnvironmentState(
            agents={Agents.AGENT_0: AgentState()}
        )
        observation, reward = self._sample()
        return observation, {"reward": reward}

    def step(self, action: dict) -> tuple:
        self.actions.append(action)
        self.step_count += 1
        observation, reward = self._sample()
        return observation, reward, self.step_count == 3, False, {}

    def finish_run(self) -> None:
        self.finished = True

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("objective", [None, "drag_min_lift_1pct"])
@pytest.mark.parametrize(
    ("elements", "lift", "drag"), [("[2]", 8.0, 2.0), ("[1,3]", 12.0, 5.0)]
)
@pytest.mark.parametrize("invalid", [False, True])
def test_saved_search_scores_use_selected_forces_and_episode_rewards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    objective: str | None,
    elements: str,
    lift: float,
    drag: float,
    invalid: bool,
) -> None:
    """Persist the selected sums in mN and the actual delivered objective."""
    overrides = [
        "agent=beacon",
        "active_elements=4",
        f"reward.elements={elements}",
        "agent.budget=3",
        "agent.init_size=2",
        "agent.candidate_pool_size=8",
        "agent.gp_n_iter=1",
    ]
    if objective:
        overrides += [
            f"objective={objective}",
            "reward.lift_constraint.target_mn=10",
            "reward.lift_constraint.penalty=linear",
        ]
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        run = build_run(
            compose(config_name="config", overrides=overrides), str(tmp_path)
        )
    env = _MeasuredEnv(run, invalid)
    monkeypatch.setattr(search, "make_env", lambda *args: env)
    config = run["process_configs"][Agents.AGENT_0]["config"]
    search.launch_beacon_agent(
        config, run["agents_config"], run["network_config"]
    )
    trials = read_trials(tmp_path)
    assert len(trials) == 3, "Persist every measured candidate"
    expected_reward = -drag - 1.9 if objective else lift / drag
    if invalid:
        expected_reward *= 2 / 3
    for trial, reset in zip(trials, env.resets, strict=True):
        scores = trial.scores
        assert scores["mean_reward"] == pytest.approx(
            expected_reward
        ), "Use delivered rewards"
        assert scores["lift_mn"] == lift, "Report only selected lift"
        assert scores["drag_mn"] == drag, "Report only selected drag"
        assert scores["n_readings"] == (
            2 if invalid else 3
        ), "Exclude failed ADC readings"
        assert (
            scores["lift_to_drag"] == lift / drag
        ), "Summarize the selected ratio"
        command = reset["reset_steps"][0][0][1]
        values = [trial.params[name] for name in config["action_names"]]
        assert len(values) == 12, "Retain controls for all active wings"
        np.testing.assert_allclose(command.data["values"], values)
        assert command.data["wait"], "Reach the candidate before measuring"
    predicted = trials[-1].extra["predicted"]
    assert set(predicted) == (
        {"mean_reward"} if objective else {"lift_mn", "drag_mn"}
    ), "Model the chosen objective or force-space novelty"
    assert env.finished, "Finish the run after the search budget"
    assert env.closed, "Close the connection after search"


@pytest.mark.parametrize("flag", ["target_refused", "path_blocked"])
def test_refused_candidates_cannot_be_recorded_as_measured_poses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """Keep completed trials and stop before attributing forces to a refusal."""
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=beacon",
                "objective=lift_max",
                "agent.budget=3",
                "agent.init_size=3",
            ],
        )
    run = build_run(cfg, str(tmp_path))
    env = _MeasuredEnv(run, invalid=False, refusal=flag)
    monkeypatch.setattr(search, "make_env", lambda *args: env)
    search.launch_beacon_agent(
        run["process_configs"][Agents.AGENT_0]["config"],
        run["agents_config"],
        run["network_config"],
    )
    assert (
        len(read_trials(tmp_path)) == 1
    ), "Preserve only the accepted candidate"
    assert len(env.resets) == 2, "Stop at the first firmware refusal"
    assert env.finished, "Request run shutdown after the refused pose"
    assert env.closed, "Release the agent connection"

"""QR-DQN integration; all learning math is supplied by SB3 Contrib."""

import json
from pathlib import Path
import signal
import time
from typing import Any, cast

from gymnasium.wrappers import FlattenObservation
from sb3_contrib import QRDQN
from stable_baselines3.common.logger import configure
import torch

from experiments.shared.agents.sac.episode_training import SACEpisodeTrainingStrategy
from experiments.shared.agents.sac.launch import replay_buffer_path
from experiments.shared.agents.sb3 import (
    DeferredResetDummyVecEnv, SaveLatestAndBest, SingleTopicActionEnv,
    evaluate_saved_model, learn_during_resets,
)
from flowgames.environment.wrappers.gymnasium_env import make_env
from flowgames.environment.types import INJECTED_KEYS_KEY


class QRDQNEpisodeTrainingStrategy(SACEpisodeTrainingStrategy):
    """Reuse SB3 off-policy replay collection and reset-window scheduling.

    QR-DQN implements the same OffPolicyAlgorithm collection interface as SAC.
    Exploration, target updates and quantile losses remain native QR-DQN code.
    SDE is disabled; no continuous actor or SAC entropy optimizer is used.
    """

    tb_log_name = "QRDQN"

    def __init__(self, model: QRDQN):
        super().__init__(cast(Any, model), log_interval=1)

    def finish_episode(self):
        start = time.perf_counter()
        super().finish_episode()
        self.model.logger.record("time/reset_training_seconds", time.perf_counter() - start)
        self.model.logger.record("time/total_timesteps", self.model.num_timesteps)
        self.model.logger.dump(step=self.model.num_timesteps)


class EpisodeRecorder(SaveLatestAndBest):
    """Use standard checkpoints and persist exact native episode returns."""

    def __init__(self, model_path: str, logdir: Path):
        super().__init__(f"{model_path}_latest", f"{model_path}_best", algorithm_name="qrdqn")
        self.scores_path = logdir / "scores.jsonl"

    def _on_step(self):
        score = self._reward_sum + float(self.locals["rewards"][0])
        length = self._steps + 1
        episode = self._episode
        done = bool(self.locals["dones"][0])
        keep_going = super()._on_step()
        if done:
            with self.scores_path.open("a") as handle:
                handle.write(json.dumps({"episode": episode, "step": self.model.num_timesteps,
                                         "episode/score": score, "episode/length": length,
                                         "unix": time.time()}) + "\n")
        return keep_going


def launch_qrdqn_agent(config, agents_config, network_config):
    """Launch the native FlowGames wrapper with discrete QR-DQN."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    config = dict(config)
    # Native spawn metadata belongs to orchestration, not the RL constructor.
    for key in config.pop(INJECTED_KEYS_KEY, ()):
        config.pop(key, None)
    torch.set_num_threads(int(config.pop("torch_threads", 1)))
    env_config = config.pop("env_wrapper_config")
    model_path = str(config.pop("model_save_path"))
    logdir = Path(config.pop("logdir"))
    logdir.mkdir(parents=True, exist_ok=True)
    total = int(config.pop("total_timesteps"))
    load_path = config.pop("model_load_path", None)
    eval_only = config.pop("eval_only", False)
    policy = config.pop("policy", "MlpPolicy")
    descriptions = env_config["action_descriptions"]
    if len(descriptions) != 1:
        raise ValueError("QR-DQN requires one joint discrete action topic.")
    topic = next(iter(descriptions))
    env = SingleTopicActionEnv(FlattenObservation(make_env(env_config, agents_config, network_config)), topic)
    if eval_only:
        if not load_path:
            raise ValueError("QR-DQN evaluation requires agent.load_model.")
        evaluate_saved_model(str(load_path), env, algorithm=QRDQN, log_name="qrdqn_eval")
        return
    training_env = DeferredResetDummyVecEnv(env)
    restored_replay = False
    if load_path:
        model = QRDQN.load(str(load_path), env=training_env, device=config.get("device", "cpu"))
        replay = Path(replay_buffer_path(str(load_path)))
        if replay.exists():
            model.load_replay_buffer(replay)
            restored_replay = True
    else:
        model = QRDQN(policy, training_env, **config)
    model.set_logger(configure(str(logdir), ["json"]))
    metadata = dict(algorithm="QRDQN", observation_shape=list(model.observation_space.shape),
                    actions=int(model.action_space.n),
                    online_parameters=sum(p.numel() for p in model.quantile_net.parameters()),
                    device=str(model.device))
    (logdir / "agent_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("[qrdqn] " + json.dumps(metadata), flush=True)
    try:
        learn_during_resets(QRDQNEpisodeTrainingStrategy(model), training_env,
                            total_timesteps=total, callback=EpisodeRecorder(model_path, logdir),
                            reset_num_timesteps=not restored_replay)
    finally:
        model.save(f"{model_path}_latest")
        model.save_replay_buffer(replay_buffer_path(model_path))
        training_env.close()

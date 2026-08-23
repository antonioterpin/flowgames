# SAC agent launcher

## Tutorial: how to configure SAC training

This launcher runs SAC (Soft Actor-Critic) training against FlowGames on
the shared Stable-Baselines3 episode-training lifecycle also used by PPO:
one complete physical episode is collected, the optimization runs while
FlowGames settles for the reset, the environment is reset explicitly, and
the next episode starts. SAC is off-policy, so its replay buffer keeps every
transition of the run and is persisted with the model.

### Config keys

#### Required
- `env_wrapper_config` (dict): FlowGames environment wrapper configuration
- `total_timesteps` (int): Total training timesteps
- `model_save_path` (str): Path to save the trained model

#### Optional
- `policy` (str): Policy architecture (`"MlpPolicy"`, default, or
  `"MultiInputPolicy"`)
- `model_load_path` (str): Saved model to evaluate or resume from
- `eval_only` (bool): Run the loaded model deterministically instead of
  training (default: false)
- Any SAC constructor argument, notably `learning_rate`, `buffer_size`,
  `learning_starts`, `batch_size`, `tau`, `gamma`, `train_freq`,
  `gradient_steps`, `ent_coef`, `target_update_interval`, `use_sde`

### Training schedule

SB3 interleaves collection and optimization according to `train_freq`;
FlowGames never pauses the physical loop, so the launcher runs the same
update rounds in the reset window instead:

| `train_freq` | updates run in the reset window |
| --- | --- |
| `(1, "episode")` (default) | after every episode: `gradient_steps`, or one per transition of the episode for `-1` |
| `(n, "episode")` | after every n-th episode: `gradient_steps`, or one per transition collected since the previous training for `-1` |
| `(n, "step")` | the rounds that completed during the episode, each `gradient_steps` (or `n` for `-1`); a partial round carries over to the next episode |

As in SB3, a round triggered before `learning_starts` transitions is
skipped, not deferred.

### Saved artifacts and resuming

A run keeps `<model>_latest.zip` (refreshed at every episode end) and
`<model>_best.zip` (the episode with the highest mean per-step reward), and
writes `<model>_replay_buffer.pkl` once at the end of the run, including
after the run-over signal a Ctrl-C triggers. The file is SB3's pickle of
the whole preallocated buffer, so `buffer_size` sets its size; with a
flattened flow-grid observation keep it far below SB3's default of one
million.

Resuming with `model_load_path` pointing at either snapshot restores the
run's replay buffer (the file is looked up next to the archive, with the
`_latest` / `_best` suffix stripped) and continues SB3's timestep, episode,
and update counters, so `learning_starts` is not served again with random
actions. Without the replay file, the model's weights are resumed and the
counters start afresh, as SB3 does.

`eval_only` with `model_load_path` rolls the saved policy deterministically
until the run ends, logging each episode's mean per-step reward in the
oracle's format.

### Example configuration

```python
config = {
    "env_wrapper_config": {
        "agent_id": "sac_agent",
        "env_node_name": "flow_env",
        "obs_polling_freq": 30.0,
        "action_descriptions": {
            "motor.action": {
                "type": "continuous",
                "size": 1,
            }
        },
        "obs_shapes": {
            "torque.filtered": (1,),
            "motor.speed": (1,),
            "action.previous": (1,),
        },
    },
    "total_timesteps": 100000,
    "policy": "MlpPolicy",
    "model_save_path": "models/sac_flowgames",
    # SAC hyperparameters (optional)
    "learning_starts": 100,
    "batch_size": 256,
    "gradient_steps": -1,
    "buffer_size": 100000,
    "train_freq": (1, "episode"),
}
```

## Source

[`src/experiments/drag_control/common/agents/sac/launch.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/drag_control/common/agents/sac/launch.py)
(launcher) and
[`sac/episode_training.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/drag_control/common/agents/sac/episode_training.py)
(the reset-window schedule); the shared lifecycle lives in
[`common/agents/sb3/`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/drag_control/common/agents/sb3/).

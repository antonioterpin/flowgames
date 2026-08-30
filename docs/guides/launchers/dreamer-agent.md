# Dreamer agent launcher

## Tutorial: how to configure Dreamer training

This launcher runs DreamerV3 training against FlowGames. Dreamer itself is
the `third_party/dreamerv3` git submodule, a fork of
[danijar/dreamerv3](https://github.com/danijar/dreamerv3) that carries only
generic real-time adaptations (finite runs, episode-boundary checkpoints, a
policy sync schedule, policy precompilation; see the fork's `FORK.md`).
The launcher validates the configuration, resolves the Dreamer config, and
runs the fork's parallel actor/learner topology on the FlowGames
environment, treating FlowGames' run-over signal as normal completion.

Clone with `--recurse-submodules`, or run `git submodule update --init` in
an existing clone; the launcher fails with that command when the submodule
is missing.

### Config keys

Validated by `utils.input_checks` before anything starts.

#### Required
- `env_wrapper_config` (dict): FlowGames environment wrapper configuration
- `dreamer_configs` (list[str]): Dreamer config blocks to merge, in order
  (e.g., `["flowgames", "size25m"]`)
- `logdir` (str): Directory template for checkpoints and logs
  (`{timestamp}` is substituted)
- `total_timesteps` (int): Episodes times steps per episode, for logging
- `model_save_path` (str): Path the run persists its model under
- `verbose` (int): Verbosity level

#### Optional
- `dreamer_overrides` (dict): dotted Dreamer config keys applied after the
  blocks (e.g., `{"jax.policy_sync_mode": "episode"}`)
- `steps` (int): Total training steps (limits training duration)
- `save_every` (int): Wall-clock checkpoint period in seconds; `0` keeps
  only the episode-boundary checkpoints
- `model_load_path` (str | None): Checkpoint of a previous run to resume
  from

### Config blocks

Blocks are merged onto the `defaults` of the fork's
`dreamerv3/configs.yaml`. Model sizes (`size12m`, `size25m`, ...) and
`debug` come from the fork; the FlowGames blocks live in
`shared/agents/dreamer/dreamer.yaml` and shadow same-named fork blocks:

| block | effect |
| --- | --- |
| `flowgames` | the FlowGames task: one physical environment on the parallel runner, logical JAX device 0, two conv stages for the flow grid, episode-boundary checkpoints (`ckpt/agent`, `ckpt/agent_best`), quiet init |
| `policy_sync_episode` | the acting policy picks up learner parameters only at episode ends (`jax.policy_sync_mode: episode`); the default installs them after every step, and `jax.policy_sync_mode: steps` with `jax.policy_sync_steps: N` refreshes every N steps |

Every key must exist in the fork's defaults; a typo fails fast.

### Example configuration

```python
config = {
    "env_wrapper_config": {
        "agent_id": "dreamer_agent",
        "env_node_name": "flow_env",
        "obs_polling_freq": 33.33,  # ~30Hz in experiments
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
    "model_save_path": "models/dreamer_flowgames.zip",
    "dreamer_configs": ["flowgames", "size25m", "policy_sync_episode"],
    "dreamer_overrides": {},
    "logdir": "logs/dreamer_experiments/{timestamp}",
    # Optional parameters
    "steps": 100000,       # Limit to 100k steps
    "save_every": 0,       # Episode-boundary checkpoints only
    "verbose": 1,
}
```

From a drag_control experiment the same selection is
`agent.dreamer_configs=[flowgames,size25m,policy_sync_episode]` and
overrides are `+agent.dreamer_overrides.<dotted.key>=<value>`.

## Source

[`src/experiments/drag_control/shared/agents/dreamer/launch.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/drag_control/shared/agents/dreamer/launch.py)
(entry point),
[`runner.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/drag_control/shared/agents/dreamer/runner.py)
(config assembly, environment factory, parallel run), and the
[`README.md`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/drag_control/shared/agents/dreamer/README.md)
of that directory for the submodule workflow.

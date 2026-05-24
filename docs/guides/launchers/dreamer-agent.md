# Dreamer agent launcher

## Tutorial: how to configure Dreamer training

This launcher runs Dreamer training against FlowBench. It wraps the Dreamer main training loop, validating configuration, loading configs, and running training with FlowBench integration.

### Config keys

#### Required
- `env_wrapper_config` (dict): FlowBench environment wrapper configuration
- `dreamer_configs` (list[str]): Dreamer config names to merge (e.g., `["flowbench", "size25m"]`)
- `logdir` (str): Directory for checkpoints and logs

#### Optional
- `steps` (int): Total training steps (limits training duration)
- `save_every` (int): Checkpoint save frequency in steps
- `verbose` (int): Verbosity level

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
    "model_save_path": "models/dreamer_flowbench.zip",
    "dreamer_configs": ["flowbench", "size25m"],
    "logdir": "logs/dreamer_experiments",
    # Optional parameters
    "steps": 100000,       # Limit to 100k steps
    "save_every": 10000,   # Save checkpoint every 10k steps
    "verbose": 1,
}
```

## Source

[`src/experiments/common/agents/dreamer/launch.py`](https://github.com/antonioterpin/flowbench-sw/blob/feat-canbus/src/experiments/common/agents/dreamer/launch.py)

# PPO agent launcher

## Tutorial: how to configure PPO training

This launcher runs PPO (Proximal Policy Optimization) training against FlowGames using the Gymnasium wrapper. It manages environment creation, policy training, and model checkpoint saving.

### Config keys

#### Required
- `env_wrapper_config` (dict): FlowGames environment wrapper configuration
- `total_timesteps` (int): Total training timesteps
- `model_save_path` (str): Path to save the trained model
- `policy` (str): Policy architecture (`"MlpPolicy"` or `"MultiInputPolicy"`)

#### Optional
Valid PPO hyperparameters are extracted and passed to the PPO constructor:
- `learning_rate` (float): Learning rate (default: 0.0003)
- `train_epochs_per_episode` (int): Optimization passes over each physical episode (default: 10)
- `train_batch_size` (int): Minibatch size during episode training (default: 64)
- `gamma` (float): Discount factor (default: 0.99)
- `gae_lambda` (float): GAE lambda (default: 0.95)
- `clip_range` (float): Clip range (default: 0.2)
- `ent_coef` (float): Entropy coefficient (default: 0.0)
- `vf_coef` (float): Value function coefficient (default: 0.5)
- `max_grad_norm` (float): Max gradient norm (default: 0.5)
- `verbose` (int): Verbosity level

### Example configuration

```python
config = {
    "env_wrapper_config": {
        "agent_id": "ppo_agent",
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
    "model_save_path": "models/ppo_flowgames.zip",
    # PPO hyperparameters (optional)
    "learning_rate": 0.0003,
    "train_epochs_per_episode": 10,
    "train_batch_size": 64,
}
```

## Source

[`src/experiments/drag_control/shared/agents/ppo/launch.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/drag_control/shared/agents/ppo/launch.py)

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
- `learning_rate` (float): Learning rate
- `train_epochs_per_episode` (int): Optimization passes over each physical episode
- `train_batch_size` (int): Minibatch size during episode training
- `gamma` (float): Discount factor
- `gae_lambda` (float): GAE lambda
- `clip_range` (float): Clip range
- `ent_coef` (float): Entropy coefficient
- `vf_coef` (float): Value function coefficient
- `max_grad_norm` (float): Max gradient norm
- `verbose` (int): Verbosity level

### Example configuration

See the [configuration source](../../../src/experiments/drag_control/setup_v1/configs/ppo_agent.py) for the current fields and settings.

## Source

[`src/experiments/shared/agents/ppo/launch.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/shared/agents/ppo/launch.py)

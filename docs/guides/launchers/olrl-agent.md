# OLRL agent launcher

## Tutorial: how to configure OLRL training

This launcher optimizes a fixed-horizon open-loop action trajectory using
Pontryagin's maximum principle (PMP). Each iteration collects a perturbed
trajectory in the environment, estimates dynamics Jacobians using recursive
least squares (RLS), and updates the action sequence. Observations are
flattened and augmented with a reward coordinate. The environment must have
one continuous action topic.

### Config keys

#### Required
- `env_wrapper_config` (dict): FlowGames environment wrapper configuration
- `model_save_path` (str): Path to save the optimized trajectory
- `steps` (int): Number of optimization iterations
- `u0` (tuple[int, float]): Trajectory horizon in steps and initial action standard deviation
- `seed` (int): Random seed
- `lr` (float): Trajectory optimizer learning rate
- `std` (float): Action perturbation standard deviation
- `s0` (float): RLS initial regularization scale
- `alpha` (float): RLS forgetting factor

#### Optional
- `reward_augmentation` (str): `instantaneous` (default) appends the current
  step reward; `cumulative` appends the accumulated episode reward.

RLS stores dense matrices and solves a linear system at each trajectory
step. For a horizon of T steps and augmented state-action dimension d,
memory scales as O(T * d^2) and computation as O(T * d^3) per iteration.
Use low-dimensional observations such as torque or motor speed; flattened
flow grids can make optimization prohibitively expensive.

The optimized trajectory is saved as a NumPy `.npy` array of shape
`(horizon, action_dim)` at the end of optimization.

### Example configuration

```bash
uv run --extra olrl python -m experiments.drag_control.setup_v1.run \
    agent=olrl agent.max_episodes=20 'agent.observations=[torque]'
```

## Source

[`src/experiments/shared/agents/olrl/launch.py`](../../../src/experiments/shared/agents/olrl/launch.py)

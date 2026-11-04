# Experiment: multielementwing control (setup v1)

## Goal

Train a Dreamer agent that moves the airfoils of the active elements of the
multielementwing (by default the first two) in a steady flow so that their lift-to-drag ratio is as
large as possible. The agent commands the position and angle of each
active airfoil, observes their pose and their load cells, and is rewarded on the
ratio of their mean lift to their mean drag.

## Hardware setup

| Component | Model / Type | Qty |
| --- | --- | --- |
| Multielementwing | Teensy with 12 servos and 8 load cells, over USB | 1 |
| Airfoils | Mounted on elements 1 and 2 | 2 |
| Propellers | MyActuator CAN motors (preset `propellers=two`: IDs 8 and 20) | 2 |

This is the default with `active_elements: 2`. Elements 3 and 4 carry no
airfoil; the firmware parks them downstream and reports their coordinates
as 0. No cylinder is mounted.

## Control

The agent controls the active elements `1..n`, with
`n = active_elements` (2 by default, 2 to 4 allowed).

- **Agent**: Dreamer (`agent=dreamer`).
- **Action**: `3 n` values in `[-1, 1]` for `x1 y1 t1 ... tn`, the
  position and angle of each active element (6 values for `x1 y1 t1 x2 y2
  t2`). The multielementwing node maps each value linearly onto the band
  `[coord_min, coord_max]` of its coordinate.
- **Observation**: `5 n` values on `multielementwing.observation`: the
  applied pose of the active elements (feedback indices `0..3n-1`) and
  their lift and drag `L1 D1 ... Ln Dn` (indices `12..12+2n-1`); 10 values
  for `n = 2`. A filter bank selects them from the 25-value feedback at the
  control rate; a force with an ADC error keeps its last valid value.
- **Reward**: `mean(L1 + ... + Ln) / max(mean(D1 + ... + Dn), min_drag)`
  over the last `reward.window_s`, read from the raw feedback. Samples
  with an ADC error are left out, and the window starts empty in every
  episode.

## Run sequence

1. **Start**: the multielementwing node moves to `home_pose` with a
   blocking `MOVE_TO`, waits `tare_settle_s` for the setup and the water to
   come to rest, and tares the load cells there. The flow must be off.
2. **Reset**, before every episode: the multielementwing moves to the home
   pose and waits until it is there, the propellers stop and start again
   at their preset speed, and the environment waits `reset_settle_s` for
   the flow to settle. The load cells keep the tare from the start.
3. **Episode**: Dreamer acts at `control_hz` for `max_steps_per_episode`
   steps and trains on the reward.

## Configuration (Hydra)

```yaml
# configs/config.yaml
defaults:
  - agent: dreamer
  - propellers: two
  - _self_

active_elements: 2          # elements 1..n, = firmware N_ACTIVE_ELEMENTS
control_hz: 30              # environment, observation and both nodes
max_steps_per_episode: 1800 # 60 s
reset_settle_s: 60.0

multielementwing:           # over shared/configs/multielementwing.yaml
  home_pose: [0, 0, 0.3, 0, 0, 0.3, 0, 0, 0, 0, 0, 0]
  coord_min: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  coord_max: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  tare_on_start: true
  tare_settle_s: 5.0

reward:
  window_s: 0.5             # 15 steps at 30 Hz
  min_drag: 0.01            # firmware force units
  lift_sign: 1.0
  drag_sign: 1.0
```

`active_elements` must equal `N_ACTIVE_ELEMENTS` of the flashed firmware,
which parks the other elements and reports their coordinates as 0. The
protocol does not report it, so FlowGames cannot check it. A Dreamer
checkpoint loads only with the `active_elements` it was trained with.

Coordinates are `x1 y1 t1 ... x4 y4 t4` in `[0, 1]`; `home_pose` and the
bands always list all 12, and the coordinates of parked elements have no
effect. A narrower band
limits the range the agent trains in; a band with equal ends holds its
coordinate. The home pose must lie inside the bands. `lift_sign` and
`drag_sign` turn the sign of a load cell if larger measured values mean
less lift or drag.

```yaml
# configs/agent/dreamer.yaml
type: dreamer
max_episodes: 10
load_model: null
dreamer_configs: [flowgames, size25m]
dreamer_overrides: {}
```

The multielementwing node starts from the shared
`shared/configs/multielementwing.yaml`, which detects the Teensy's data
port; a fixed port goes into the `multielementwing` section of
`local.yaml`. The propellers load `shared/configs/myactuator.yaml` with
the motors of the selected preset.

Outputs: `results/experiments/multielementwing_control/<timestamp>`, with
Dreamer's logs, replay and checkpoints under `logs/`.

## Simulation

With `FLOWGAMES_SIM=true` the multielementwing is the generic simulated
actuator, whose feedback echoes the last command and has no forces, and
the propellers are the simulated MyActuator motors. The observation then
holds the commanded pose and zero forces, and the reward is 0. This checks
the wiring and a few Dreamer steps on a laptop. On a CPU, Dreamer's policy
and training share the one JAX device:

```bash
FLOWGAMES_SIM=true uv run python -m \
    experiments.multielementwing_control.setup_v1.run \
    agent.max_episodes=2 max_steps_per_episode=30 reset_settle_s=1 \
    +agent.dreamer_overrides.jax.platform=cpu \
    "+agent.dreamer_overrides.jax.train_devices=[0]"
```

## Modes of operation

### Training on the setup

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run
```

Before the first run, check the home pose and both ends of every band with
`CHECK_TARGET`, for example with block 6 of
`tests/hw_diagnostics/multielementwing/actuator_bench.py`, and start with
still water so the tare is taken without flow.

### Training with three elements

Flash the firmware with `N_ACTIVE_ELEMENTS = 3`, mount an airfoil on
element 3 and check its band, then run:

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    active_elements=3
```

### Resume from a checkpoint

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    agent.load_model=/abs/path/to/logs/ckpt/agent
```

Dreamer saves `logs/ckpt/agent` (latest) and `logs/ckpt/agent_best` (best
episode) at every episode end.

## Logged signals

- The 25-value multielementwing feedback and the `5 n`-value observation
  (filter bank input and output)
- The propeller speeds
- The actions, observations and rewards of every step in Dreamer's replay
  under `logs/replay/`
- Per-episode score and length (`logs/scores.jsonl`), Dreamer training
  metrics (`logs/metrics.jsonl`), and W&B when enabled

The agent RPC endpoint selects an available port by default. Set
`agent_rpc_port=<port>` to use a fixed endpoint; it must differ from each
component port. Component port overrides retain their `FLOWGAMES_*_PORT`
environment variables.

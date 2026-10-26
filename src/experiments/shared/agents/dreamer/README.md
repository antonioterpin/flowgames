# Dreamer agent

FlowGames drives [DreamerV3](https://github.com/danijar/dreamerv3) through
a fork, checked out as the git submodule `third_party/dreamerv3`
([antonioterpin/dreamerv3](https://github.com/antonioterpin/dreamerv3)).
The fork carries only generic adaptations (finite runs, episode-boundary
checkpoints, a policy sync schedule, policy precompilation; see its
`FORK.md`) and knows nothing about FlowGames. Everything FlowGames-specific
lives here:

| file | role |
| --- | --- |
| `paths.py` | puts the submodule on `sys.path` (`dreamerv3`, `embodied`) |
| `launch.py` | the agent process entry point (`launch_dreamer_agent`) |
| `runner.py` | config assembly, the FlowGames env factory, the parallel run |
| `dreamer.yaml` | FlowGames config blocks layered over the fork's `configs.yaml` |
| `key_adapter.py` | maps topic names and optionally flattens selected Box observations at the Gym boundary |
| `utils.py` | launcher config validation |

## Working with the submodule

The setup_v1 experiment exposes `agent.flow_encoder=cnn|mlp` (default `cnn`).
The MLP option supplies `flatten_observation_keys: [vision.flow]` in the
Dreamer `env_wrapper_config`. The adapter then advertises `(H*W*2,)` and
reshapes both reset and step observations without changing values or the
underlying environment. Both encoder and decoder use the fork's vector
branches; the decoder handles signed flow through its symlog-MSE head.
This requires no fork changes. Native flow publication, reward calculation
and logging remain on the original grid. Use a fresh model when changing
representation.

```bash
git clone --recurse-submodules https://github.com/antonioterpin/flowgames.git
# or, in an existing clone:
git submodule update --init
```

To pick up new fork commits, bump the pointer and commit it like any file:

```bash
cd third_party/dreamerv3 && git fetch && git checkout <commit> && cd -
git add third_party/dreamerv3 && git commit
```

The fork's tests run from its root with the FlowGames environment
(`-o addopts=""` keeps FlowGames' pytest options, coverage included, out of
the submodule). `tests/units/experiments/test_dreamer_fork_suite.py` runs the
same command, so the pinned fork is gated here too:

```bash
cd third_party/dreamerv3 && uv run --project ../.. python -m pytest \
    -p no:cacheprovider -o addopts="" \
    embodied/tests/test_configs.py embodied/tests/test_from_gym.py \
    embodied/tests/test_float_images.py \
    embodied/tests/test_jax_agent_options.py \
    embodied/tests/test_parallel_lifecycle.py \
    embodied/tests/test_policy_precompile.py embodied/tests/test_policy_sync.py
```

## Citation and license

The fork, like upstream, is distributed under the MIT License. If you use
this code, please cite:

> Hafner, Danijar and Pasukonis, Jurgis and Ba, Jimmy and Lillicrap,
> Timothy. "Mastering Diverse Control Tasks through World Models."
> Nature, 2025.

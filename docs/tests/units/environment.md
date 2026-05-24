# Environment Subsystem Tests

| File / Folder | What it tests |
|---|---|
| `test_state.py` | `FlowBenchEnvironmentState` immutability, structural sharing, GC behavior |
| `test_types.py` | JAX PyTree compatibility of `FlowBenchAction`/`FlowBenchFeedback`, `FlowBenchInfo` state semantics, `FlowBenchCmd` roundtrips |
| `test_latest_measures_thread_safety.py` | Concurrent `on_topic` writes never produce torn arrays |
| [Finite State Machine](environment-fsm.md) | Initialization, actions, observations, full cycles, thread safety, lock overhead |
| `wrappers/` | Gym/Gymnasium wrapper API contracts |

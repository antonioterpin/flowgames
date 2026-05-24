# Environment Subsystem Tests

| File / Folder | What it tests |
|---|---|
| `test_state.py` | `FlowGamesEnvironmentState` immutability, structural sharing, GC behavior |
| `test_types.py` | JAX PyTree compatibility of `FlowGamesAction`/`FlowGamesFeedback`, `FlowGamesInfo` state semantics, `FlowGamesCmd` roundtrips |
| `test_latest_measures_thread_safety.py` | Concurrent `on_topic` writes never produce torn arrays |
| [Finite State Machine](environment-fsm.md) | Initialization, actions, observations, full cycles, thread safety, lock overhead |
| `wrappers/` | Gym/Gymnasium wrapper API contracts |

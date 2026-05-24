# Environment FSM Tests

| File | What it tests |
|---|---|
| `test_fsm_init.py` | Initial agent phases based on obs_spec and sync mode |
| `test_fsm_observations.py` | Observation delivery: partial obs, async/sync release |
| `test_fsm_actions.py` | Action handling: async/sync barriers, double-action denial |
| `test_fsm_full_cycle.py` | Complete cycles across all sync configurations |
| `test_fsm_thread_safety.py` | Concurrent barrier release (sync-actions, sync-obs) with yielding containers |
| `test_fsm_lock_overhead.py` | Cycle time under worst-case load (parametrized by agents, topics, lock strategy) |

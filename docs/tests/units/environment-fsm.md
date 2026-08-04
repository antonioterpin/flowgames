# Environment FSM tests

| File | What it tests |
|---|---|
| `test_fsm_init.py` | Initial agent phases based on obs_spec and sync mode |
| `test_fsm_observations.py` | Observation delivery: partial obs, async/sync release |
| `test_fsm_actions.py` | Action handling: async/sync barriers, double-action denial |
| `test_fsm_deny_paths.py` | Observation-side DENY branches: `on_obs_consumed` / `on_obs_requested` reject an agent that is not in OBS_AVAILABLE, both before its first observation and right after it consumed one |
| `test_fsm_async_agents.py` | Per-agent async obs/actions: async agents bypass the sync barriers, per-topic freshness reporting via `on_obs_requested` |
| `test_fsm_full_cycle.py` | Complete cycles across all sync configurations |
| `test_fsm_thread_safety.py` | Concurrent barrier release (sync-actions, sync-obs) with yielding containers |

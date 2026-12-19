# Agent tests

`tests/units/agents/` mirrors `src/flowgames/agents/`, the configuration
types every launcher and the FSM are built from.

| File | What it tests |
|---|---|
| `test_types.py` | Per-agent pacing and cached-observation configuration, required `topic`/`include_age` dictionaries, rejection of malformed or duplicate entries and removed formats, and factory/update preservation;  `AgentsConfig.make` async-agent handling: async obs and/or actions per agent, sync defaults, unknown-agent rejection; shared filter validation and custom filter registries |

## Coverage notes

- How the FSM *acts* on `async_obs` / `async_actions` is covered by the
  [FSM tests](environment-fsm.md); this folder covers only how the
  config that drives it is built and validated.

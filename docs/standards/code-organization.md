# Code organization & readability

## Code style

- Prefer **clear, explicit code** over clever or compact code.
- Avoid introducing new abstractions unless they reduce complexity.
- Match existing patterns in the codebase before inventing new ones.

## Logging vs. `print`

- Library code (`src/flowgames/`) MUST NOT print. Every message goes through a `goggles` logger, so it reaches the console, the JSONL log, and W&B alike.
- Experiment drivers (`src/experiments/`) print to stdout for the messages that describe the **run itself** rather than the system under study:
  - CLI headers and solver/trial summaries;
  - lifecycle progress (`Setting up environment...`, `Shutting down...`, `reaping N spawned process(es)`);
  - diagnostics interleaved with a relayed child process's stdout;
  - machine-readable markers a parent process parses back (e.g. the team-scores marker in `open_loop_optimization`).
- Everything an experiment **measures** still goes through `goggles`.

Rationale: goggles handlers run in a dedicated host subprocess reached over a socket, so their console output is neither ordered against the driver's own stdout nor visible to an in-process capture (`capsys`). Driver messages also straddle the logger's lifetime--they are emitted before `gg.attach` and after `gg.finish`--and teardown reapers such as `_force_kill_spawned` in [`assemble.py`](../../src/experiments/viewer_demo/common/assemble.py) SIGKILL whole process trees that can contain the goggles host. `print` is the only channel guaranteed to work at those points.

## Console handlers

- There is exactly **one** console-handler definition: `flowgames.logging.attach_console()`. Entry points call it (with wider `scopes` if they own another scope tree); nobody constructs `gg.ConsoleHandler(...)` directly, and a pre-commit hook enforces that.
- **Never pass a level**: it follows `FLOWGAMES_DEBUG`. goggles deduplicates handlers by name alone, first attach wins, so a divergent level silently fixes verbosity for every process sharing the socket.
- Attach **from a function**, never at module import: importing a module must not mutate global logging state.

See [observability](../guides/observability.md#console-output) for the full rationale.

## Logging scope naming

All logging goes through `goggles`. Scopes passed to `get_loggers()` MUST:

- Be dot-separated.
- Be rooted at the top-level package (`flowgames`).
- Go from coarse to fine.
- Stop at the **hardware / simulation / software boundary**--do not include class, file, or algorithm names.

Examples:

| File | Scope |
|---|---|
| `flowgames/torque/hw/torque_sensor.py` | `flowgames.torque.hw` |
| `flowgames/torque/sim/sin/actuator.py` | `flowgames.torque.sim` |
| `flowgames/actuation/hw/myactuator/actuator.py` | `flowgames.actuation.hw` |

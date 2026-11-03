# Code organization & readability

## Code style

- Prefer **clear, explicit code** over clever or compact code.
- Avoid introducing new abstractions unless they reduce complexity.
- Match existing patterns in the codebase before inventing new ones.

## Logging vs. `print`

- Components and experiment drivers emit measurements, progress and diagnostics through Goggles. Launchers attach the existing console and storage handlers before the first message and finish logging after their children stop.
- Sensors emit readings; experiment launchers configure their storage handlers. Analysis tools consume the recorded data.
- Keep stdout for command results, relayed subprocess output and machine-readable protocols such as the team-scores marker. These outputs are consumed directly by a user or another process.
- Shutdown recovery may print when logging is unavailable. In particular, the reaper in [`assemble.py`](../../src/flowgames/environment/assemble.py) kills process trees that may contain the Goggles host. Recovery messages after logging shuts down go directly to stderr.

The logging pre-commit check scans direct `print` calls under `src/`.
Its exceptions name the CLI, subprocess-protocol, and recovery functions
that own direct output. New runtime diagnostics should use the existing
logger. Run `python scripts/check_console_handler.py` to check the repository.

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
| `flowgames/actuation/myactuator/hw/actuator.py` | `flowgames.actuation.myactuator.hw` |

## Actuator modules

Each motor has a package under `flowgames/actuation/<model>/`. Its
`config.py` defines the settings used by both backends. `hw/` contains the
driver, protocol, and device CLI; `sim/` contains the simulated actuator.
Model-specific calculations live beside these directories. Shared motion
planning lives in `flowgames/actuation/trajectory.py`.

The actuator factory loads the selected model and backend. Public configuration
classes remain available from `flowgames.actuation`.

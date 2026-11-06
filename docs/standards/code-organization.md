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
| `flowgames/torque/gsv3/hw/sensor.py` | `flowgames.torque.gsv3.hw` |
| `flowgames/torque/simulation.py` | `flowgames.torque.sim` |
| `flowgames/actuation/myactuator/hw/actuator.py` | `flowgames.actuation.myactuator.hw` |

## Component modules

Organize device code as `flowgames/<family>/<integration>/<backend>/`:

- A **family** defines the component's role and interface: `actuation`,
  `torque`, `loadcell` or `vision`.
- A **device integration** owns a supported device or assembly. Use its
  established name, such as `kstx06plus`, `gsv3`, `optolution` or
  `multielementwing`. `loadcell/can` names the existing CAN load-cell
  integration; shared CAN transport belongs in `flowgames.can`. These names
  need not all be manufacturer model numbers.
- A **backend** implements that integration on hardware (`hw/`) or in
  simulation (`sim/`). Add a device-specific simulator when its behavior
  depends on that device, such as its joint limits or motor IDs.

Keep a device's configuration, geometry, timing and calibration tools in its
integration package. Both backends import shared modules there: for example,
`kstx06plus/timing.py` owns the setpoint period. Name shared modules for their
purpose rather than collecting unrelated code in `shared.py` or `utils.py`.
Wire protocols used only by the driver and its CLI may stay under `hw/`.

Interfaces, factories, publishers and launchers shared by a family stay at
its root. Reusable simulators stay there too: `actuation/ideal.py`,
`vision/synthetic.py`, `torque/simulation.py` and `loadcell/simulation.py`.
The sensor simulators generate measurements or read the simulated channel;
they do not emulate GSV-3 serial or CAN transport. They currently accept the
supported device's configuration without requiring a new config hierarchy.
Components without separate backends, such as the filter bank and simulated
water channel, keep their existing packages.

Keep implementations in named modules (`hw/actuator.py`, `sim/actuator.py`,
etc.). Package `__init__.py` files expose configuration or backend classes;
an integration's root must not import its hardware backend. Existing public
configuration imports and configuration keys such as `actuator_model`
remain available.

Keep configuration and model registrations separate from the device interface
and construction logic. Factories load the selected backend when constructing
a device; discovery uses the same registration without constructing it.
Configuration imports and simulation must not load hardware backends.
Hardware selection must not load unrelated device drivers.

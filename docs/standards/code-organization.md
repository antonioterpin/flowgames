# Code organization & readability

## Code style

- Prefer **clear, explicit code** over clever or compact code.
- Avoid introducing new abstractions unless they reduce complexity.
- Match existing patterns in the codebase before inventing new ones.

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

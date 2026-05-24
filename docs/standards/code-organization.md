# Code organization & readability

## Code style

- Prefer **clear, explicit code** over clever or compact code.
- Avoid introducing new abstractions unless they reduce complexity.
- Match existing patterns in the codebase before inventing new ones.

## Logging scope naming

All logging goes through `goggles`. Scopes passed to `get_loggers()` MUST:

- Be dot-separated.
- Be rooted at the top-level package (`flowbench`).
- Go from coarse to fine.
- Stop at the **hardware / simulation / software boundary**--do not include class, file, or algorithm names.

Examples:

| File | Scope |
|---|---|
| `flowbench/torque/hw/torque_sensor.py` | `flowbench.torque.hw` |
| `flowbench/torque/sim/sin/actuator.py` | `flowbench.torque.sim` |
| `flowbench/actuation/hw/myactuator/actuator.py` | `flowbench.actuation.hw` |

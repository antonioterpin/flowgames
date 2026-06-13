---
description: First-time orientation before making changes
---

# Orientation

Use when working on the project for the first time, or returning after a long absence. Goal: build a mental model of the system before touching code.

1. **Read the architecture overview.**
   [`docs/guides/architecture/overview.md`](../guides/architecture/overview.md) covers the system overview, repository layout, and core concepts. Pay attention to:
   - The two-part structure: `src/flowgames/` (reusable library) vs `src/experiments/` (experiment scripts that consume the library).
   - The hardware/simulation toggle (`FLOWGAMES_SIM=true`): every hw driver has a sim counterpart; code never needs to branch on this manually.
   - The component model: all nodes inherit from `ComponentNode` and share a lifecycle (`start_episode`, `stop_episode`, `stop`).

2. **Understand the communication model.**
   [`docs/guides/architecture/communication.md`](../guides/architecture/communication.md) explains how agents and the environment talk to each other:
   - TinyROS: lightweight pub/sub for sensor and actuator data.
   - Portal RPC: `perform_action` / `get_obs` for agent-environment interaction.
   - The FSM enforces per-agent ordering; the environment never reasons about it directly.
   - Sync modes (global `obs_barrier`; per-agent `async_obs` / `async_actions`) determine whether agents wait for each other.

3. **Read environment internals (if touching the env or FSM).**
   [`docs/guides/architecture/environment.md`](../guides/architecture/environment.md) covers initialization, setup phase, action submission, the FSM state diagram, observation/reward generation, reset steps, and shutdown.

4. **Understand the wrapper API (if writing or integrating agents).**
   [`docs/guides/architecture/wrappers.md`](../guides/architecture/wrappers.md) covers the Gym/Gymnasium adapter, action-space normalization (`[-1, 1]`), and the Gym vs Gymnasium return-signature difference.

5. **Review the standards.**
   Skim [`docs/standards/`](../standards/index.md) before writing code--in particular [`code-organization.md`](../standards/code-organization.md) (logging scope naming) and [`linting-formatting.md`](../standards/linting-formatting.md) (import rules).

6. **Confirm the environment works.**
   Run the test suite:
   ```bash
   uv run pytest
   ```
   All tests should pass before you write a single line.

7. **Pick the right workflow for your task.**
   | Task | Workflow |
   |---|---|
   | New feature | [`feature.md`](feature.md) |
   | Bug fix | [`bugfix.md`](bugfix.md) |
   | Refactor | [`refactor.md`](refactor.md) |
   | External API exploration | [`api-validation.md`](api-validation.md) |
   | Documentation only | [`docs.md`](docs.md) |

**Done criteria:**
- You can describe what `src/flowgames/environment/env.py`, `src/flowgames/actuation/actuator.py`, and `src/flowgames/agents/types.py` do without looking them up.
- You know which module owns the code you intend to change.
- `uv run pytest` passes.

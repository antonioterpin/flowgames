# Device utilization

## GPU management

- Always run `nvidia-smi` to check what GPUs are available.
- Unless specified differently by the user, run everything on the first free GPU.
- Make sure to kill running processes that you've started and don't leave them hanging at the end of your work.

---

## Logging isolation

Use a separate logging socket for each independent run. See
[logging isolation](../guides/observability.md#process-isolation-operational) for details.

- Every separate process started by an agent must use a unique `GOGGLES_SOCKET`.
- Do not reuse the same `GOGGLES_SOCKET` across concurrent agent-started processes on the same machine.
- Prefer assigning a unique socket path per process start, for example:
  ```bash
  GOGGLES_SOCKET="$(mktemp -u --tmpdir gg-XXXXXX.sock)" uv run pytest
  ```

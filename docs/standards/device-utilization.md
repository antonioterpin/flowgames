# Device utilization

## GPU management

- Always run `nvidia-smi` to check what GPUs are available.
- Unless specified differently by the user, run everything on the first free GPU.
- Make sure to kill running processes that you've started and don't leave them hanging at the end of your work.

---

## Goggles logging isolation

goggles routes a user's logs through a single shared per-user socket, so
concurrent processes that don't isolate will cross-talk (and one drops with a
broken-pipe warning when another exits). There is no `GOGGLES_PORT` knob — only
`GOGGLES_SOCKET` isolates.

- Every separate process started by an agent must use a unique `GOGGLES_SOCKET`.
- Do not reuse the same `GOGGLES_SOCKET` across concurrent agent-started processes on the same machine.
- Prefer assigning a unique socket path per process start, for example:
  ```bash
  GOGGLES_SOCKET="$(mktemp -u --tmpdir gg-XXXXXX.sock)" uv run pytest
  ```

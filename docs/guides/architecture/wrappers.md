# 🎮 Gym / Gymnasium wrappers

This document describes the Gym and Gymnasium wrappers for `FlowGamesEnvironment`.

**Related:** [overview](overview.md) | [communication](communication.md) (underlying communication model) | [environment](environment.md) (environment internals)

---

## 📖 Overview

The wrappers provide a standard RL interface (`reset`, `step`) while the real FlowGames environment runs in a separate process and is accessed via RPC. They are thin adapters over the Portal RPC channel, compatible with Stable Baselines 3, DreamerV3, and other RL frameworks.

---

## 🔄 Gym vs Gymnasium

Both wrappers expose the same underlying FlowGames environment and behave identically. The only difference is the episode termination return signature:

- **Gym** returns a single `done`.
- **Gymnasium** returns `terminated` and `truncated`.

---

## 🔗 Connection behavior

The wrappers require an active RPC connection to a running `FlowGamesEnvironment`. If the connection fails (environment not running, wrong host/port, timeout), the wrapper raises an exception immediately. This avoids silent misconfiguration.

---

## 🎯 Action space semantics

### Normalization

Continuous and quantized actions are normalized:

- Continuous actions lie in `[-1, 1]`.
- Discrete actions are quantized representations of values in `[-1, 1]`.

> [!WARNING]
> **No rescaling in wrapper**: The wrapper does not rescale actions. Rescaling to physical units (RPM, N*m, rad) is handled inside the actuator nodes, not in the wrappers.

> [!NOTE]
> **MoE actions exception**: Mixture-of-Experts actions represent categorical decisions (e.g. expert selection) and are not normalized. They are encoded as integer identifiers and forwarded as-is.

### Structured, topic-based actions

The wrappers expose a structured action space using `gym.spaces.Dict`. Each entry corresponds to a FlowGames action topic, and each topic may have a different action type (continuous, discrete, or MoE).

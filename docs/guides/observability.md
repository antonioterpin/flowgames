# 📊 Observability: logging, metrics & W&B grouping

FlowGames logs **everything** through goggles (the `robo-goggles` logging
facade, imported as `gg`), which fans out to the console and to Weights &
Biases. This page documents *what* is logged, *how* it is grouped, and -- most
importantly -- *why* it is structured this way.

The short version: we want to monitor every node, and we want the data grouped
so that any single run, any single node, and any single episode can be
inspected in isolation **or** compared across repetitions. The grouping is not
cosmetic -- it is what makes the scientific discoveries possible (see
[Why this matters](#why-this-matters)).

---

## The grouping hierarchy

Every logged value lands at a fixed position in a four-level hierarchy:

```
flowgames                       <- W&B project
\- experiment                   <- what we are running   (e.g. drag_control_v1)
   \- training run              <- one repetition of it  (e.g. ppo_drag_v1_20260608_142233)
      \- node                   <- which component       (env, motors, vision, sine, ...)
         +- summary             <- whole-run series, one per node
         \- episodic (episodes) <- per-step series, rotated every episode
```

- **Experiment** -- the *kind* of run. Set from the env config `experiment`
  field; reaches W&B as the run-config key `experiment`.
- **Training run** -- a *single repetition* of that experiment, so re-running
  the same experiment produces sibling runs you can overlay. Set from
  `training_run_name` (a timestamped name); reaches W&B as `training_run`.
- **Node** -- the component that produced the value (`env`, an actuator, the
  camera, an agent, ...). Carried as the per-logger `node_id`.
- **Summary vs episodic** -- two loggers per node, distinguished by the
  per-logger `type` (`summary` vs `episodes`). See the next section.

All four are set in code -- nothing to wire per run:

```python
# src/flowgames/environment/env.py  (W&B handler, attached once)
gg.WandBHandler(name=f"flowgames_wandb_{self.name}",
                project=WANDB_PROJECT,
                console_scopes=[f"flowgames.summary.{self.name}"],
                system_metrics_scopes=[f"flowgames.summary.{self.name}"],
                config={"experiment": self.experiment,
                        "training_run": self.training_run_name,
                        **self.wandb_extras})

# src/flowgames/logging.py  (two loggers per node)
gg.get_logger(f"flowgames.summary.{name}",   scope=..., config_wandb={"node_id": name, "type": "summary"})
gg.get_logger(f"flowgames.episode{N}.{name}", scope=..., config_wandb={"node_id": name, "type": "episodes"})
```

### One handler, one run

The environment attaches that handler and nobody else does. goggles keys
handlers by name, so a second `WandBHandler` on the `flowgames` scope is a
second `wandb.init` -- two runs, each receiving every metric, image and video,
and in two different projects as soon as `FLOWGAMES_WANDB_PROJECT` is set.

Experiment entry points therefore contribute their run-identifying fields
(trial id, swept parameters, motor layout, solver, ...) through the env config
key `wandb_extras`, which the environment merges into the run config above.
Set `use_wandb: false` in the env config to disable W&B for a run; console
logging is independent of it.

---

## Summary vs episodic -- and why both

Each node owns **two** loggers, created by
[`create_component_loggers`](../../src/flowgames/logging.py) and refreshed
across episodes by `stop_episode_logging` / `start_episode_logging`:

| | Summary (`type: summary`) | Episodic (`type: episodes`) |
|---|---|---|
| Scope | `flowgames.summary.<node>` | `flowgames.episode{N}.<node>` |
| Lifetime | the whole run, one continuous series | reset every episode (`N` increments) |
| Answers | "how is the run progressing *across* episodes?" | "what happened, step by step, *inside* episode N?" |
| RL examples | episode **return** / score, loop frequency, totals, lifecycle timings | **reward**, **observation**, **action**, sensor readings -- **per step** |
| Time axis | seconds since run start | seconds since *episode* start (so episodes overlay) |

The split is deliberate. The end-of-episode summary (a single return) tells you
*whether* a policy is improving. It does **not** tell you *how* the system got
there. For that you need the **within-episode trajectory** -- the reward,
observation and action at every step -- which is exactly what the episodic
logger captures, on a per-episode time axis so repeated episodes line up and
can be compared.

### Payload logger lifetime

Payload loggers are cached for the current component and active episode.
Stopping an episode releases its payload logger, including final shutdown;
the summary payload logger remains available across episodes. Creating a
new component logging context clears the prior payload cache. Queued
payloads remain owned by the logging transport until delivered or discarded.

Episodic `log_payload` calls add `/episode<N>` to the supplied base name.
Local storage uses the name and step to form
the filename; the scope alone does not prevent overwrites after a step reset.
For example, local PIV pairs are stored losslessly as
`vector_fields/vision/image_pair/episode0_0.npy`, then
`vector_fields/vision/image_pair/episode1_0.npy`. The run's `log.jsonl` records their
episode, timestamp, and path. Existing files overwritten by older runs cannot
be recovered by this naming change; newly started processes use the new paths.

### Why this matters

Active flow control produces *counter-intuitive dynamics*. A control action can
first move the measured drag the "wrong" way before the intended effect takes
over -- **non-minimum-phase-like behavior**. Such a response is invisible in an
end-of-episode scalar; it only shows up in the per-step reward / observation
trajectory **inside** an episode. Logging both levels -- and grouping them per
node, per episode, per training run -- is what lets us *find* these phenomena and
compare them across repetitions. See
[activefluidcontrol.com](https://activefluidcontrol.com) for the kinds of
discoveries this fine-grained monitoring enables.

> [!NOTE]
> This is why the demos set `publish`/`log` flags generously and why launchers
> log command, feedback, and timing rather than just a final score: the goal is
> to monitor *everything*, then group it so any slice is one filter away.

---

## What a value looks like

Log a single metric with
[`log_value`](../../src/flowgames/logging.py):

```python
log_value(value, prefix="motors/measured_speed", logger_type="episodic")
```

- **Key layout** -- `prefix` is split on the first `/` into
  `<node>/<topic>`; the value is logged under that key. So everything a node
  emits is namespaced under the node, e.g. `motors/measured_speed`,
  `env/score`, `vision/flow`.
- **Time axis** -- by default, `log_value` attaches
  `custom_step={"time": now - start_time}` (seconds since run or episode
  start). A wall-time axis (not a raw step counter) is what lets series from
  *different nodes and different episodes* be aligned and overlaid.
- **Array sanitization** -- the environment's observation/measurement path
  (`_sanitize_log_value` in
  [`environment/env.py`](../../src/flowgames/environment/env.py)) summarizes
  image arrays and numeric or boolean vectors longer than 64 elements before
  sending them to Goggles. Short vectors keep indexed metrics. Agent
  observations retain their original values and shapes; `log_value` itself
  performs no reduction.

Use `log_values(metrics, logger_type, sampled_at=sample_time)` for metrics
from the same sample. Pass full metric prefixes and a sample time from
`time.perf_counter()`. Camera array statistics use processing start time.
Acquisition and publication timings use their respective completion times
where those events have distinct time coordinates.

Grouped metrics share a W&B history row and `_step`. Plot and export series
using `custom_step.time` as the time coordinate. Use each metric's populated
rows when replaying a series.

### Collection recordings

Collection exports use a synchronous `LocalStorageHandler` for images,
acquisition arrays, and metadata. Each capture or export owns its handler and
closes it after the last event. This makes payloads available to validation
before the command returns. Each directory's `log.jsonl` records the payload
paths; completion metadata is written last. These offline writes use the
handler directly, independently of the shared transport host.

### Large observation summaries

Goggles' dictionary logger expands a vector into one scalar event per element.
A 1,026-value observation at 30 Hz therefore requests 30,780 events/s before
other metrics. Summarizing large vectors keeps logging volume independent of
packet length. Full payload capture remains the producing component's
responsibility.

Summaries always include `mean`, `min`, and `max`. Reduction budgets are:

| Array shape | Include `median` | Include `std` |
|---|---|---|
| Vector longer than 64 elements | Up to 16,384 elements | Up to 65,536 elements |
| Image-like array (2-D, 3-D, or 4-D) | Both `H,W` at most 128 | Both `H,W` at most 256 |

For 3-D/4-D arrays, the image dimensions determine the budget; channels and
batch dimensions do not. Dashboards that used indexed metrics for vectors
longer than 64 elements should use the summary keys or the producer's full
payload recording.

### Standard prefixes / keys

| Key pattern | Logger | Meaning |
|---|---|---|
| `timing/<node>/<metric>_s` | episodic | duration of an operation, in seconds (suffix `_s`) |
| `loop_freq_hz` | summary | a node's measured loop rate in Hz |
| `<node>/measured_<mode>` | episodic | a measured quantity (e.g. speed) |
| `measurements/<topic>` | episodic | received topic data (sanitized) |
| `<agent_id>/reward`, `/cumulative_reward`, `/score` | episodic/summary | RL signals |
| `<node>/total_<...>` | summary | counters logged once at shutdown |
| `<node>/total_<...>_publish_attempts` | summary | producer enqueue attempts; not confirmed remote deliveries |
| `<node>/transport/<topic>-><subscriber>.<callback>` | transport | exact per-subscriber delivery and backpressure health |

Latency metrics use the suffix `_ms`; durations use `_s`. Keep to these so the
W&B panels stay consistent across nodes and setups.

### Transport health

Every FlowGames node owns a Goggles logger with `type: transport`. It emits a
dictionary for every topic/subscriber pair at least once per second while
publishing and once more during lifecycle completion or shutdown. Each
dictionary contains:

| Field | Meaning |
|---|---|
| `attempted_total` | producer enqueue attempts for this subscriber |
| `dispatched_total` | values handed to Portal |
| `completed_total` | callbacks that returned successfully |
| `dropped_total` | values rejected or discarded before dispatch |
| `coalesced_total` | stale hot-topic values replaced by a newer value |
| `failed_total` | dispatched callbacks that raised or disconnected |
| `in_flight_depth` | active Portal RPCs (always 0 or 1) |
| `queue_depth` | deliveries waiting behind the active RPC |
| `backpressure_count_total` | distinct full-queue episodes |
| `backpressure_s_total` | cumulative time with a full queue, including an active episode |

Backpressure and transport failures also produce rate-limited Goggles warnings.
This distinction is important: launcher totals ending in
`_publish_attempts` show producer activity, while `completed_total` proves that
the subscriber actually processed the values.

---

## Viewing it in W&B

Runs land in the **`flowgames`** project (override with
`FLOWGAMES_WANDB_PROJECT`). To navigate the hierarchy:

1. **Group by `experiment`** -- separates drag-control from open-loop from the
   viewer demo, etc.
2. **Then by `training_run`** -- each repetition of an experiment is its own run;
   grouped siblings overlay so you can compare repeats.
3. **Filter by `node_id`** -- isolate one component (e.g. only `motors`).
4. **Filter by `type`** -- `summary` for the across-episode view, `episodes` for
   the within-episode trajectories.

A typical workspace:

```
flowgames (project)
\- experiment = drag_control_v1
   +- training_run = ppo_drag_v1_...A    (repetition A)    overlay to
   \- training_run = ppo_drag_v1_...B    (repetition B)    compare repeats
      +- node=env     type=summary    ->  return, score, timing/*_s
      +- node=env     type=episodes   ->  reward / obs / action per step, episodes 0,1,2,...
      +- node=motors  type=summary    ->  loop_freq_hz, totals
      +- node=motors  type=episodes   ->  measured speed per step
      \- node=vision  type=episodes   ->  flow stats per step
```

---

## Console output

Everything logged under the `flowgames` scope also reaches the terminal,
through a **single** console handler. Attach it with the one helper -- never
with a hand-rolled `gg.ConsoleHandler(...)`:

```python
from flowgames.logging import attach_console

attach_console()                                     # the flowgames tree
attach_console(scopes=["flowgames", "experiments"])  # + an experiment driver
```

`create_component_loggers` already calls it, so a node that creates its own
loggers is done; entry points that merely *surface* other nodes' logs (viewer,
dashboard, diagnostics, calibration) call it themselves, from inside a
function -- attaching at import time would mutate global logging state just by
importing the module.

Why a helper: goggles identifies handlers by **name alone**, globally across
every process sharing the socket, and the first attach of a name wins -- a
later handler with that name is dropped, config and all. Call sites that
spelled the name differently therefore printed every message once per
spelling, and a call site that spelled the *level* differently silently fixed
verbosity for the whole machine (which is how `FLOWGAMES_DEBUG` became a
no-op in some entry points). `attach_console` builds one identical handler --
name `flowgames.console`, level `DEBUG` under `FLOWGAMES_DEBUG` and `INFO`
otherwise -- so the dedup is a harmless no-op. Scopes are *not* part of the
dedup key, so widening them stays effective. The
`no-console-handler-outside-logging` pre-commit hook
(`scripts/check_console_handler.py`) fails any console handler built outside
[`flowgames/logging.py`](../../src/flowgames/logging.py).

---

## Process isolation (operational)

goggles routes each user's logs through one shared per-user socket, so running
two FlowGames processes at once makes their logs cross-talk. Give each its own:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-<unique>.sock uv run python -m ...
```

The path only needs to be unique per running process. This is about *transport
isolation*, separate from the W&B *grouping* above.

---

## Troubleshooting memory growth

Measure the environment and Goggles logging host separately. Record process
identity, RSS, queue depths, drop counts, payload shapes, and logging rates at
matching episode boundaries. The environment's send queue and the logging
host's handler queue are independent; an empty client queue does not establish
that storage has caught up. FlowGames' per-subscriber Portal transport metrics
above describe a separate delivery path from these Goggles queues.

| Observation | Owner to inspect | Next check |
|---|---|---|
| Client send queue grows | Serialized frames waiting for transmission | Check events per observation and producer rate; summarize large vectors. |
| Host queue grows while the client drains | Events waiting for handlers or storage | Measure handler throughput and payload encoding cost; compare requested and saved samples. |
| Objects survive collection after queues drain | Caches, callbacks, idle worker locals, or class-level JITs with static `self` | Inspect type-count deltas and references; use weak references to verify discarded instances are collectible. |
| RSS grows without comparable tracked-object growth | Native buffers, device allocations, or allocator caches | Profile those allocations separately; Python object counts do not cover them. |

Garbage collection cannot reclaim reachable queue entries or cache-owned
objects. Compare counts after collection at equivalent reset boundaries, and
retain counts or weak references in the profiler rather than lists of heap
objects that would keep them alive.

Queue limits that drop overflow require an explicit data-loss policy. An
event-count limit does not bound bytes or prove complete capture. Validate
saved sequence IDs and acquisition timestamps across episode stop and
shutdown when complete recording is required.

The dated reproduction measurements and historical hardware limitations live
in [PR #336](https://github.com/antonioterpin/flowgames/pull/336), linked to
[environment retention #326](https://github.com/antonioterpin/flowgames/issues/326)
and [camera storage #328](https://github.com/antonioterpin/flowgames/issues/328).

---

## Related

- [Environment lifecycle](architecture/environment.md) -- where episode
  transitions rotate the episodic logger.
- [Manual testing](manual-testing.md) -- `GOGGLES_SOCKET` usage per check.

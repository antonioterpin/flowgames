# 🔄 Environment lifecycle

This document describes how the FlowGames environment initializes, operates, and shuts down. It covers design choices that are relevant when extending or modifying the environment code.

**Related:** [overview](overview.md) | [communication](communication.md) (sync semantics) | [wrappers](wrappers.md)

> [!NOTE]
> **Scalability**: The current architecture is designed to work efficiently for a number of agents on the order of tens.

---

## 1. 🔧 Initialization

Initialization constructs the environment object and wires together all static components. No hardware processes are started at this stage.

The environment receives its configuration and dependencies as explicit inputs. Tests can replace those dependencies, and separate environments can use different setups.

Node ports and `AgentsConfig.env_agent_rpc_port` accept `0` for automatic
local allocation. The environment resolves them together, after adding any
simulation node and before creating servers or children. Components and
agents receive the same resolved configuration; the caller's input remains
unchanged. Positive ports are fixed, and duplicate endpoints on the same
host are rejected. Remote hosts require fixed ports.

Set `FLOWGAMES_PORT_OFFSET` to an integer to shift every fixed node and agent
RPC port by that amount, including explicit per-node overrides and remote
endpoints. For example, `FLOWGAMES_PORT_OFFSET=1000` moves configured ports
2000 and 2222 to 3000 and 3222. Negative offsets are allowed. Shifted ports
must stay within 1-65535; invalid settings fail before startup. Port `0`
remains automatic and the chosen port is not shifted. Preflight checks use
the shifted endpoints. Viewer HTTP and other application ports use their
own settings.

Automatic ports are chosen from sockets that can bind locally and avoid
all fixed ports in the run. Selection sockets close before the servers
bind, so an external process can still claim a selected port during startup.
The resolved endpoints are available on `env.network_config` and
`env.agents_config` for clients started outside the environment.


What happens during initialization (in order):

**Configuration & Validation:**
- `config_validation` validates inputs.
- Configuration paths are resolved and loaded (config files converted to dictionaries).
- All environment metadata is stored: name, agents_config, network_config, process_configs, reward_fns.

**Automatic simulation setup** (if applicable): If `simulation` config is provided and `FLOWGAMES_SIM=true`:
  - Water channel node is injected into process_configs
  - `update_state_fn` is bound using `functools.partial`
  - Network config is rebuilt with simulator connections automatically wired

**Topic Filters & Logging:**
- Environment topic filters are loaded and compiled for data transformation.
- Logger infrastructure is initialized for general and episodic logging.
- Video logging buffers are initialized for optional video capture.

**FSM & Callbacks:**
- Instantiates a finite state machine (`FlowGamesFSM`) and interacts with it only through event handlers (never mutates FSM internals).
- Topic subscription callbacks are dynamically created from callback names specified in the TinyROS network configuration.

**Node & Server Initialization:**
- Initializes the TinyROS node for network communication.
- Starts a dedicated Portal server for agent-environment RPC, decoupled from TinyROS topics/messages.
- Binds `perform_action` and `get_obs` methods as RPC endpoints.

**State & Action Validation:**
- Initializes `FlowGamesEnvironmentState` to track agent phases and measurements.
- Computes `allowed_action_topics` from topics it publishes (excluding command topics) and stores for validation.

**Concurrency Infrastructure (critical):**
- Creates shutdown coordination: `_closing` flag, `_rpc_calls_active` counter, `_rpc_calls_drained` condition for graceful RPC draining.
- Creates episode transition coordination: `_episode_transition` flag to block RPC during component reset.
- Creates done flag tracking: sets to ensure agents observe `episode_done` / `run_done`.
- Records the name of the single W&B handler `_init_loggers` attached, so shutdown can detach it.

**Background Workers:**
- Starts `_new_episode_worker` thread to handle episode transitions.
- Starts `_shutdown_worker` thread to coordinate graceful shutdown.
- Both run as daemon threads, meaning they won’t prevent the program from exiting; when the main thread ends, they may be stopped automatically and forcefully.

**Conventions:**

> [!WARNING]
> **FSM state mutations**: FSM state can only be modified through FSM event handlers; the environment must not mutate it directly. Invalid actions targeting topics outside `allowed_action_topics` raise a `ValueError` and terminate the run.

---

## 2. 🚀 Setup phase

The setup phase starts external processes defined in `process_configs`.

### process_configs convention

`process_configs` is a dictionary mapping a **process identifier** (agent ID or TinyROS node name) to a configuration dictionary containing:

- `type` *(str)*: Descriptive label.
- `launch_fn_name` *(str)*: Name of the launcher function in `launcher_fns`.
- `config` *(dict)*: Configuration passed to the launcher function (including startup parameters such as initial actuator commands).

All launcher functions use the same call signature: `(config, agents_config, network_config)`.

### Startup sequence

1. Any invalid process configuration causes setup to fail immediately.
2. During setup, the environment rejects RPC calls.
3. Non-agent processes are started first.
4. Setup waits until every started component reports `ready` (via `info_topic`) or fails with an explicit error.
5. If a component crashes or reports `fatal` during startup, setup fails immediately.
6. After all components are ready, agent processes are started.
7. After agents start, `reset()` is executed to initialize all components to their initial state.
8. A `start_episode` command is sent to all components to start the episodic logging.
9. RPC calls are enabled only after setup is fully complete.

---

## 3. ➡️ Action submission

Agents submit actions using `FlowGamesAction`, which contains an `agent_id` and a dictionary mapping topics to action values. An action may contain any subset of the environment's allowed topics, and not all fields need to be populated at once--agents may command different topics at different times.

Key semantics:

- There is no binding between an agent and a fixed set of action topics.
- The environment routes actions by topic name.
- Validation is limited to checking that target topics belong to `allowed_action_topics`.
- Submitting an action stores it in the environment state and generates an FSM event. The FSM may respond with `APPLY_ACTION` outcomes, which trigger per-agent action application.

---

## 4. 🔀 Finite state machine

The environment relies on an explicit event-driven FSM to enforce correct ordering of agent-environment interactions.

### Role and scope

- The environment reports events to the FSM, which replies with what is valid to do next.
- The FSM is the single source of truth for agent progress.
- It encodes logical permissions, not environment logic.
- It tracks which actions and observations have been received.
- The environment interacts with the FSM only through event handlers returning `FSMOutcome` instructions.

### Agent phases

Per-agent phases define what an agent is allowed to do:

| Phase | Meaning |
|---|---|
| `WAITING_FOR_OBS` | Agent is waiting for the environment to produce a new observation |
| `OBS_AVAILABLE` | Observation is ready; agent may call `get_obs` |
| `COMPUTING_ACTION` | Agent has consumed the observation and is computing |
| `ACTION_SUBMITTED` | Agent submitted an action; waiting for application |

Phases are stable until an explicit FSM event triggers a transition.

**Special case (agents with empty `obs_spec` and `reward_spec`):** Agents that do not require observations or reward topics may be treated as immediately ready for the first cycle, because there is nothing to block on. This immediate transition happens when `obs_barrier = false`, or when `obs_barrier = true` and all sync-obs agents have empty `obs_spec` and `reward_spec`.

**Special case (`async_obs` agents):** these agents never enter the phase cycle at all. They are initialized to `WAITING_FOR_OBS` and never leave it: `on_obs_requested` answers them before the readiness check and returns `RETURN_OBS` unconditionally, and the environment skips `on_obs_consumed` for them. Two consequences:

- Repeated `get_obs` calls are always valid. An `async_obs` agent may request consecutive observations **without calling `perform_action` in between**; a sync-obs agent doing the same is denied with reason `observation not available`. (Outside the FSM, both are still answered `ready=false` during an episode transition or shutdown.)
- For `async_obs` agents, delivery status describes progress; see the observation response fields below.

### Barrier participation

| Barrier | Quorum | Excluded |
|---|---|---|
| Cross-agent obs barrier (`obs_barrier`) | agents with `async_obs = false` | `async_obs` agents |
| Sync-action barrier | agents with `async_actions = false` | `async_actions` agents |
| Episode transition (`episode_done` delivery) | **every** configured agent | none |
| Shutdown (`run_done` delivery) | **every** configured agent | none |
| Component readiness, reset steps, `start_episode` / `stop_episode`, `stop` | processes with a command topic | all agents (they have none) |

Each async flag excludes an agent from its own barrier only: an `async_obs = true, async_actions = false` agent still holds the action barrier for everyone else. The two done-flag barriers apply no filter, so agents that hold no step barrier -- including non-acting ones such as the viewer -- still participate in them. Both are bounded by a 2 s delivery timeout, after which the environment logs the agents still missing and proceeds. See [communication.md](communication.md) for the agent-facing view.

### State diagram

```{mermaid}
stateDiagram-v2
    state "Sync actions and observations" as block1 {
    state3  : WAITING_FOR_OBS
    state4: OBS_AVAILABLE
    state1: COMPUTING_ACTION
    state2: ACTION_SUBMITTED
    state1 --> state2 : The agent submits an action
    state2 --> state3 : The action is applied <br/>(after all agents have submitted)
    state3 --> state4 : The observation is ready <br/>(after all agents' observations are ready)
    state4 --> state1 : The agent gets the observation
    }

    state "Async actions and observations" as block2 {
    state7: WAITING_FOR_OBS
    state8: OBS_AVAILABLE
    state5: COMPUTING_ACTION
    state6: ACTION_SUBMITTED
    state5 --> state6 : The agent submits an action
    state6 --> state7 : The action is applied (immediately after submission)
    state7 --> state8 : The observation is ready (immediately after observation arrives)
    state8 --> state5 : The agent gets the observation
    }
```

The mixed configurations (sync actions + async observations, or vice versa) follow the same state structure; only the triggering conditions differ and can be inferred from the two extremes above.

### Sync / async semantics

The semantics of synchronous and asynchronous actions and observations are defined at the workflow level in [communication.md](communication.md). At the environment level, they are enforced exclusively through FSM transitions and permissions.

Observations can complete only after every `reward_spec` topic has arrived at least once per episode; `obs_spec` requires fresh measurements each cycle.

### Thread safety

> [!NOTE]
> **Thread-safe FSM**: The FSM is thread-safe with all event handlers protected by `FlowGamesLockManager`, guaranteeing:
> - Concurrent calls cannot corrupt FSM internal state
> - Sync barriers cannot be released twice due to races
> - Event ordering is enforced even when agents call concurrently
> - Lock manager can use either single global lock or per-agent locks
> Thread safety is validated by stress tests that force real concurrency and amplify unlucky interleavings.

### Error semantics

- `DENY` outcomes indicate invalid ordering and are treated as logic errors, except for normal polling via `get_obs`.
- A `DENY` during `on_action_applied` or `on_obs_consumed` indicates a bug in environment-FSM integration.

---

## 5. 👁️ Observation and reward generation

The environment implements only minimal, instantaneous logic:

- Any computation that derives new quantities from observations (e.g. filter banks) is performed by external nodes.
- Agents or dedicated external nodes retain observation and reward histories.
- Post-processing of rewards (normalization, scaling, clipping) is delegated to agents.

### Observations

- Observations are produced from incoming TinyROS topics, plus the optional environment clock topic below.
- When the FSM approves, the environment constructs the observation dict from `state.latest_measurements`.
- If any required topic is missing when the FSM approves, the environment raises an error. For `async_obs` agents, the response contains the available topics and marks partial deliveries as incomplete.

**The environment subscribes on every agent's behalf.** It subscribes to the topics the network config assigns to it, caches the latest value per topic in `state.latest_measurements`, and serves `get_obs` out of that cache. Agents hold no bus subscription of their own -- they reach these values only through the agent RPC interface. Actions the environment publishes are echoed into the same cache, so an agent can list another agent's action topic in its `obs_spec` and observe the commanded value alongside the measured one.

The cache holds one slot per topic until a newer value arrives or an episode boundary clears it. The environment reports each topic's `obs_freshness` (`fresh` / `pending` / `stale`) relative to the agent's last complete delivery -- see [communication.md](communication.md).

### Environment clock

The optional `clock` config block makes the environment publish a simulated-time topic through the same `on_topic` path as bus topics:

```yaml
clock:
  topic: environment.clock  # must not collide with any bus topic
  tick_hz: 30.0             # value advances 1 / tick_hz seconds per tick
```

An agent that lists the clock topic in its `obs_spec` gets a complete (steppable) delivery only when a fresh tick has arrived, so the tick rate bounds its observation-action loop. This is how open-loop agents with no sensor requirements are paced: without the clock they step as fast as the RPC round-trip allows and exhaust `max_steps_per_episode` in seconds (issue #146).

Clock behavior:

- The published value is `tick * (1 / tick_hz)` in seconds, restarting from 0 at every episode start, so waveforms sampled at the clock are reproducible from phase 0 without wall-clock anchoring.
- With `max_steps_per_episode` set, the environment requests the episode transition after that many accepted ticks. The per-agent step-count check still applies; under clock pacing an agent cannot step more often than the ticks, so the tick budget fires first.
- Ticks are dropped during episode transitions (like any topic) and the tick count restarts with the next episode.
- Ticks are real time: the wall interval between them is the same `1 / tick_hz` the published value advances by, so simulated and wall seconds are one clock and a sim run is comparable to a hardware run sample for sample.
- The clock topic is produced by the environment itself; config validation rejects a topic that collides with a bus topic the environment subscribes to or publishes.

See `flowgames/environment/clock.py` for the implementation.

### Rewards

- Rewards are computed only when the FSM approves observation consumption.
- Reward functions operate on the full global environment state, not agent-local state.
- Reward functions must explicitly reference topic names--this coupling is intentional to make dependencies visible.
- New reward functions must be registered in `reward_fns`.

### History

Agents that need a history, such as the last K images, should store it locally. A dedicated node or environment wrapper can also maintain history when several consumers need it.

---

## 6. 🔄 Reset

The environment reset procedure is defined by `reset_spec`, a list of reset steps. Each step is a list of `(node_name, FlowGamesCmd)` pairs.

### Step semantics

- A step is complete only after all addressed nodes report `ready`.
- The next step starts after the current step completes.
- Component acknowledgements are bounded by `component_ready_timeout_s`
  (120 s by default).
- Environment-local data collection is bounded by
  `data_collection_timeout_s` (120 s by default).

Within a step:
- **Parallel across nodes**: commands targeting different nodes are dispatched without waiting for each other.
- **Sequential per node**: if a node appears multiple times in the same step, the environment waits for `ready` between consecutive commands to that node.

Initial component startup has its own `component_startup_timeout_s` budget
(180 s by default). On any readiness expiry, the environment logs a terminal error
and elapsed timing metric. Component failures include state, last error, PID,
and liveness and transition the component to `fatal`; data-collection failures
include the step, topic, and last-message context.

### Logging lifecycle during reset

- Run-level logging uses `run_start_time` from component config.
- Episodic logging is enabled on `start_episode` and disabled on `stop_episode` (and on final `stop`).
- Components keep publishing topics even when episodic logging is off.

> [!WARNING]
> **Logging boundary mismatch**: Communication delay can cause component-side logging boundaries to not exactly match the true episode boundaries.

### Available commands by component type

Valid commands for each component type are listed in `VALID_CMDS` in the corresponding source file:

- **Actuators**: `src/flowgames/actuation/controller.py`
- **Torque sensors**: `src/flowgames/torque/publisher.py`
- **Camera / Vision**: `src/flowgames/vision/publisher.py`
- **Environment**: `src/flowgames/environment/env.py`
- **Filter bank**: `src/flowgames/aux_nodes/filter_bank/publisher.py`
- **Shared commands**: `src/flowgames/component.py`

---

## 7. 🛑 Shutdown

Shutdown is performed via `close()` and follows a fixed sequence:

1. **Stop accepting new RPC calls and drain active calls**: Sets `_closing` flag to reject new `perform_action` and `get_obs` calls. Waits for in-flight RPC calls and reset work, including collection callbacks, to finish before component teardown.

2. **Ensure agents observed run_done**: Waits up to 2.0s for **every** configured agent to observe `run_done=True` via at least one `get_obs` call, ensuring graceful agent termination. No agent is exempt: the quorum is the full agents config, with no `async_obs` / `async_actions` filtering, so non-acting agents are counted too. Only `get_obs` acknowledges -- `perform_action` is rejected during shutdown without marking the caller as seen. On timeout the environment logs the agents still missing and proceeds.

3. **Publish stop command**: Sends `stop` command to all components with command topics that are currently running and not in error/fatal/terminated state. Skips failed components gracefully. Waits up to 5.0s per future for all stop publishes to complete.

4. **Terminate agent processes**: Joins all agent processes with a 120.0s timeout each. Force-kills any remaining agent processes that don't terminate in time.

5. **Log final scores (if enabled)**: If `_log_final_score` flag is set, logs final episode scores.

6. **Terminate component processes**: Joins all non-agent component processes with a 120.0s timeout each. Force-kills any remaining component processes that don't terminate in time.

7. **Shut down servers**: Closes the agent RPC server and shuts down the TinyROS node, which closes all network connections.

Graceful shutdown of hardware resources is delegated to the corresponding external nodes.

**PID registry**: the environment registers every process it spawns in the central PID registry (`flowgames/pids.py`) right after `start()`, and removes the record only once the process is confirmed dead (the `close()` sweep, `kill_process`, or the entry points' `force_kill_spawned`). A record that outlives the environment is therefore exactly the trace of a process shutdown failed to reap; `python -m flowgames.pids` (or `scripts/reap_orphans.sh`) lists and reaps them, guarded against PID reuse by the recorded kernel starttime.

> [!WARNING]
> **No guarantees under `SIGKILL`**: If the process is killed with `SIGKILL`, no cleanup code runs. External processes may remain alive, and hardware may stay in its last commanded state. Use `SIGKILL` only as a last resort, and recover with the PID registry above (see the [manual testing guide](../manual-testing.md#resource-management-and-cleanup) for the full procedure, including putting the hardware back in a safe state).

### Agent-supplied reset steps

Add `{"from_agent": "agent0"}` to `reset_spec` where the agent's commands
should run. The agent passes ordinary reset steps through Gym's `options`:

```python
env.reset(options={"reset_steps": [[("foil", FlowGamesCmd(
    command="set_actuators",
    data={"actuation_mode": "position", "values": candidate, "wait": True},
))]]})
```

Fixed steps run immediately, in order. At an agent insertion point, reset
waits for that agent's submission; later agents do not delay earlier steps.
Each agent submits fresh steps every episode, and an empty list completes
its contribution. `agent_reset_timeout_s` bounds each wait (default 120 s).
A missing, stopped, or timed-out agent prevents the remaining steps from running.

Each submission is copied and validated in full before acceptance. Agents
cannot submit `stop`, `start_episode`, or `stop_episode` commands.
The environment accepts only `sleep` with a finite, nonnegative `duration`
and `data_collection` for local reset measurements. A timed collection specifies
`topic`, `duration` in seconds, and `fn(samples)`, which aggregates copied payloads
in arrival order into a dictionary of named metrics. The interval starts when
the callback is registered and ends without waiting for a final message. The
aggregation receives an empty list if no messages arrive and decides whether
that is valid. Its metrics are saved in reset state and logged under
`data_collection`.

`env.collect_data(topic, duration, aggregate)` provides the same collection
operation directly and returns the aggregation's result. Duration must be
positive and finite. Shutdown cancels collection and removes its callback.

For condition-based calibration, omit `duration`: `fn(state, message)` runs on
each message and returns `(updated_state, metrics)`, setting `state.extra.ready`
when finished. This mode retains the `data_collection_timeout_s` deadline.

Experiment baselines share `reference_metrics` from
`experiments.shared.data_collection`, which averages finite scalar or array
samples into a named reference. Timed collection uses it directly as the
aggregation function. The shared `collect_reference` callback uses the same
aggregation for a rolling window and marks ready after every component's
mean remains in the configured range for the required duration. Drag min/max
binds this callback to its torque topic and saves `torque_reference`.

Configure `reset_command_validators={"foil": validate_foil_command}` to check
component-specific commands. Each callable receives a `FlowGamesCmd` and
raises `ValueError` for unsupported commands or arguments. Validators run
for both fixed and submitted steps before dispatch; they must not send commands.

Shutdown cancels sleeps, component waits, collection, and agent waits.
No subsequent reset commands are published. Teardown waits for an in-flight
publication or collection callback to finish. Episode logging and timing
start only after reset completes and components and agents are ready.

Gym reset information includes the initial observation's `reward` and the
monotonic `episode_started_s` timestamp, so evaluators can score every
recorded observation and align sensor records with the episode.

Reset and step feedback expose `episode_started_s` and
`episode_elapsed_s`, measured by the environment. Agents can use these
timestamps to align recordings without starting a separate episode clock.

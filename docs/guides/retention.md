# Episode retention investigation

This records the October 27, 2026 investigation of
[issue #326](https://github.com/antonioterpin/flowgames/issues/326).
GC scheduling controls when pauses occur; it cannot reclaim reachable
logging backlogs or objects rooted in compilation caches.

## Reproduced environment cause

The original pinball observation packed two 16x16x2 fields, time, and reward
into a 1,026-element vector. The environment summarized 2-D arrays but passed
1-D arrays through unchanged. Goggles' dictionary logger emits one scalar
event per vector element. At 30 steps/s this packet alone requests 30,780
logging events/s, before timing, action, reward, and component logs.

The archived run `04_train_10ep_seed0_after-gc-fix` confirms this expansion:
its first episode contains 1,888,605 metrics under
`flowgames.episode0.agent0`, totaling 683,828,468 JSONL bytes. The packet keys
are `agent0/vision.flow_reference_0` through `_1025`. The first two recorded
GC object counts are 325,084 and 1,403,479; collection at that boundary
reclaimed zero objects.

A CPU-only reproduction used the handoff's `309fa4f` pinball orchestration,
simulated motors and camera, a scripted sine agent, a lightweight FlowGym
estimator, and local Goggles storage. Six 300-step episodes ran at 30 Hz with
0.1-second reset waits. Restoring the original flat packet reproduced the
growth without hardware, Dreamer training, W&B, or large camera images:

| Completed episodes | Tracked objects | Client send queue | RSS (MB, decimal) |
|---|---:|---:|---:|
| 1 | 452,508 | 136,259 | 467.2 |
| 2 | 625,780 | 309,548 | 566.6 |
| 3 | 803,624 | 487,379 | 671.1 |
| 4 | 976,372 | 660,067 | 766.5 |
| 5 | 1,176,688 | 860,343 | 877.0 |

Type-count deltas attribute essentially all growth to Goggles `_SendItem`
instances. At these boundaries `gc.collect()` reclaimed zero objects; the
send queue still owned those frames. With the later handoff's 2-D packet,
ten 300-step episodes stayed near 316,000 objects with no sustained client
backlog. Handoff commit `24cb642` had changed the packet to 2-D specifically
to avoid per-element logging.

The general fix summarizes numeric or boolean vectors longer than 64 values
as mean/min/max and size-budgeted median/std. Small action and motor-feedback
vectors retain their individual channels. Observation values and shapes
sent to agents are unchanged. This removes dependence on an experiment
reshaping its data merely to select the logging policy.

Applying this fix to the same flat-packet reproduction (six 300-step episodes)
kept all five post-episode boundaries between 316,223 and 316,322 tracked
objects, with 0-2 client frames pending and RSS between 391.9 and 392.2 MB.
The estimator, agent, packet shape, and logging destination were unchanged.
This A/B check isolates the environment's observation logging policy.

This is a reproduced retaining owner and a mechanism consistent with the
archived hardware behavior. The archived run contains no heap snapshots or
queue measurements, so it cannot establish that every retained object in
that historical process had this owner.

## Other confirmed lifetimes

- **FlowGames payload loggers:** the cache kept one logger for every episode,
  and survived component logging reinitialization. Episode stop now releases
  its payload logger; a new component clears the prior cache. This is small
  metadata growth, not the million-object backlog.
- **FlowGym enrichment:** a class-level JIT with static `self` rooted every
  estimator used for cache scoring. Ten discarded estimators remained alive
  after GC and were released only by `jax.clear_caches()`. An instance-owned
  compiled function lets discarded estimators be collected while reusing
  compilation on live instances. This cache-enrichment path is separate from
  the streaming pinball inference path. The fix is in
  [FlowGym #73](https://github.com/fbanelli/flowgym/pull/73), the fork pinned
  by FlowGames; public FlowGym main/dev lack this enrichment implementation.
- **Goggles idle workers:** sender, reader, and dispatcher locals retained
  their last frame or payload while waiting for new work. The host also kept
  finished reader-thread objects for every disconnected client. These are
  independent of queue overload and require explicit reference cleanup.
- **Goggles shutdown admission:** an encoder finishing after the sender
  stopped could leave its frame in a dead queue, including SHM allocated
  after cleanup. Synchronous emission then waited five seconds for the
  stopped sender. Final admission is now atomic with shutdown/socket
  failure, and rejected frames release their SHM. Closed hosts also reject
  new control operations. Nine regression cases fail on the original code.
- **FlowGames simulation JITs:** quieting solvers and particle-rendering
  cameras had the same static-`self` ownership problem as FlowGym enrichment.
  Exercising and discarding three instances left them reachable after GC.
  Instance-owned compiled methods fix both lifetimes while retaining
  compilation reuse; see [#337](https://github.com/antonioterpin/flowgames/pull/337).
  These simulation paths are separate from the archived physical run.

## Host storage backlog is separate

With 2,000 32x32x2 float32 events and a blocked handler, the host accumulated
1,999 events while the client queue was empty. Blocking the socket reader
instead accumulated 1,975 client frames while the host queue was empty.
GC cannot release either queue. [Goggles #251](https://github.com/antonioterpin/goggles/pull/251) adds an opt-in
`GOGGLES_MAX_PENDING_EVENTS` limit with drop warnings and shared-memory
cleanup. Its default remains unbounded; event counts do not bound bytes,
and dropping events is unsuitable when complete capture is required.

The handoff's slow PNG writer and 52 GB storage-host backlog are therefore
separate from environment retention. Raw-array recording and episode gating
reduce that workload; neither proves lossless hardware capture. See
[issue #328](https://github.com/antonioterpin/flowgames/issues/328).

## Verification and remaining measurements

The regression tests cover bounded event volume, unchanged observations,
small-vector compatibility, and payload-logger release. FlowGym and Goggles
have separate weak-reference and overload regressions in their repositories.
The simulation profiles take type counts and RSS after explicit collections
at reset boundaries and inspect the environment's own send queue. They do
not keep heap objects between snapshots.

A combined smoke run used FlowGames `7ee8c83`, Goggles `1cdc1d5`, and FlowGym
`a36e7e4` for ten 90-step simulated viewer-demo episodes. Across nine
post-episode boundaries, tracked objects stayed at 292,973-293,008, RSS at
381.8-381.9 MB, and the client queue at 0-2 frames. Goggles' subsequent
shutdown-admission fix was additionally checked by its full test suite.

The FlowGames logging and simulation fixes pass their full randomized CPU
suites, changed-line coverage gates, and type checks. Goggles passes its full
suite and type checks. FlowGym's full CPU suite produced 2,996 passes and 21
failures; all 21 failures also reproduce on the untouched base `1ed3b00`.
Its new lifetime/reuse tests and changed-file lint/type checks pass. Existing
repository-wide docstring/formatting failures and seven strict documentation
warnings also reproduce on that base. FlowGym's remote CI could not start
because of an account billing/spending-limit block.

The cross-repository PRs must be merged and the dependencies released/pinned
before normal FlowGames installs pick up the Goggles and FlowGym changes.
FlowGames' own logging fix works with its currently locked dependencies.

For physical validation, record environment and logging-host RSS separately,
plus each process's queue depth and drop counts. Compare object-type deltas
at equivalent reset boundaries. Keep the camera resolution, estimator,
episode duration, logging configuration, and process identity with the
measurements. An empty client queue says nothing about the host queue, and
GC object counts omit many byte buffers and native/device allocations.

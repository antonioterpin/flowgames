# ⏱️ Real-time tuning

The control pipeline paces itself with short sleeps (sim camera frames,
actuator feedback, agent loops). The OS therefore sets a hard floor on loop
jitter: if `time.sleep(33ms)` occasionally wakes 500ms late, every loop on the
machine stalls by 500ms -- no flowgames-side change can prevent it. This page
is the checklist for diagnosing and tuning that.

## Symptom

Rare inter-publish gaps of 0.1-3s at any pipeline rate, with all per-step work
timers tiny. The nodes self-report the root cause in the logs:

```
grab pacing sleep overshot: requested 34.4ms, overshot by 846ms
camera pair dt 880ms (grab1 880ms, grab2 0ms)
```

If you see these warnings, the stall happened inside a `time.sleep` -- measure
the machine before touching flowgames.

## Diagnose

Zero-dependency probe (run standalone, or alongside a demo -- coincident
timestamps prove the stall is machine-level, not in-process):

```bash
uv run python -m tests.sim_diagnostics.wakeup_latency_probe --seconds 120
```

Healthy bare metal: overshoot p99.9 < 1ms and no events. With `rt-tests`
installed, `cyclictest` is the canonical equivalent:

```bash
sudo cyclictest -t1 -p80 -i1000 -D60s   # report: Max latency in us
```

If events persist, look below the kernel (root required):
`journalctl -k --since "-10min"` during a stall window, and
`sudo turbostat --quiet --show SMI sleep 30` (a climbing SMI count means
firmware is freezing cores -- update the BIOS / disable aggressive power
management).

## Tune

Bracket experiment runs with the scripts (they save and restore the previous
state):

```bash
sudo scripts/experiment_startup.sh    # performance governor, idle states
                                      # clamped to <=50us, nvidia persistence
# ... run the experiment ...
sudo scripts/experiment_shutdown.sh   # restore saved state
```

For scheduler-side causes you can additionally run the demo under
`sudo chrt -f 10 <command>` (SCHED_FIFO preempts CFS noise; it does not beat
SMIs). Heavier options (core isolation via `isolcpus`/`nohz_full`, BIOS
C-state control) are rarely needed at 20-80Hz.

## What flowgames already does

- Pacing is bounded reset-on-wake: a late wake costs one late frame, never a
  catch-up burst.
- Every topic/subscriber pair has an independent bounded delivery worker. A
  stalled callback cannot block acquisition or healthy subscribers; hot-topic
  queues coalesce to the newest pending value.
- The sim camera serves pre-generated pairs (no per-frame GPU work) and the
  vision GPU memory is preallocated (`FLOWGAMES_VISION_PREALLOCATE_FRACTION`).
- The environment disables automatic cyclic GC during episodes by default,
  collects at episode boundaries before the next start signal, and restores
  GC on shutdown. See [environment GC configuration](../experiments/configs/environment.md#garbage-collection)
  for the opt-out and timing metrics. The camera process manages its own GC
  separately.
- Sleep overshoots > 50ms and camera pair gaps > 150ms are logged
  automatically, so stalls self-attribute in every run.
- Transport records attempted, completed, failed, dropped, coalesced, queue,
  in-flight, and backpressure metrics per subscription. Use
  `completed_total`, not producer publish-attempt counters, when checking that
  every required value arrived.

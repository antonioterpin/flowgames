# Recording tests

Episode snapshots and video clips use independent recording components.

| File | What it tests |
|---|---|
| `test_node.py` | Snapshot deadlines, episode boundaries, startup policy, backend selection, and clean shutdown. |
| `test_launcher.py` | Readiness, cancellation, fatal errors, and cleanup on every launcher exit. |
| `test_config.py` | Recording settings reject unsupported modes and invalid timing values without PIV settings. |
| `test_simulation.py` | Synthetic snapshots and video recording without the PIV pipeline. |

## Network integration

| File | What it tests |
|---|---|
| `network/test_network_settings.py` | Independent decoder settings and invalid clip timestamps. |
| `network/hw/test_progress.py` | Packet timestamp progress, split progress lines, stalls, closed pipes, and reconnects. |
| `network/hw/test_clip_recovery.py` | Failed or empty exports retain source recordings and remove incomplete output; successful clips replace output atomically. |
| `network/hw/test_clip_overlap.py` | Real FFmpeg exports reject stale footage, retain sources for recovery, and accept partial overlap in finalized and live recordings. |
| `network/hw/test_network.py` | Decoding, packet recording, reconnects, real FFmpeg clips, concurrent shutdown, and preservation of sources after clip failures. |

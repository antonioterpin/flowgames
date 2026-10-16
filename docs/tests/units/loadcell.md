# Load Cell Tests

`tests/units/loadcell/` mirrors `src/flowgames/loadcell/`: the lift/drag
load cell on CAN node 108. The driver tests run against
`tests/support/fake_load_cell.py`, a fake node 108 on the fake Kvaser
channel that answers like the firmware.

| File / Folder | What it tests |
|---|---|
| `hw/test_load_cell_protocol.py` | The CAN byte layout, pinned from the firmware: telemetry, command and reply IDs on node 108; telemetry as lift then drag (float32 LE, mN) with NaN passed through and anything but 8 bytes refused; every command's exact unpadded bytes (tare, calibrate with a proof mass, confirm, abort, the two sign flips, the parameter dump, node address, bitrate) and the values each refuses (a proof mass under 0.1 g, the broadcast address, a bitrate the node lacks); tare's bare `Ack`/`Nack` and the other `_OK_`/`_E1_`/`_E2_` replies; `_CAL_` stage and error pushes (a malformed one raises), and which stages wait for the operator; the parameter dump reassembled from its 8-byte frames |
| `hw/test_can_load_cell.py` | The driver on a fake node 108: startup taking the run lock before the channel opens, then waiting for a first reading (a silent node, or one at another address, raising with the channel and lock released; no Kvaser driver raising `ImportError`); refused, sending nothing, while an operator tool holds the lock, and releasing everything when the channel will not go bus-on; `read()` as `[lift, drag]` in mN, the node's NaN passed through, both NaN once stale, other nodes' frames (commands included), `_CAL_` pushes, dump chunks and short frames ignored, surviving read errors; `tare()` as exactly `_T_` to `0x026C0000`, NaN from the `_T_` until a reading taken after the settle, returning only once settled, answered only by `Ack`/`Nack` (`Nack` and silence raising); the watchdog: another sender's `_T_`, `_LD_` or `_PARAM_` latching a fault that makes `read()` and `tare()` raise, failing startup when heard during it, the first command reported; `close()` ending the thread, idempotent, and the `with` form |

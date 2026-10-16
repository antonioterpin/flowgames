# Load Cell Tests

`tests/units/loadcell/` mirrors `src/flowgames/loadcell/`: the lift/drag
load cell on CAN node 108.

| File / Folder | What it tests |
|---|---|
| `hw/test_load_cell_protocol.py` | The CAN byte layout, pinned from the firmware: telemetry, command and reply IDs on node 108; telemetry as lift then drag (float32 LE, mN) with NaN passed through and anything but 8 bytes refused; every command's exact unpadded bytes (tare, calibrate with a proof mass, confirm, abort, the two sign flips, the parameter dump, node address, bitrate) and the values each refuses (a proof mass under 0.1 g, the broadcast address, a bitrate the node lacks); tare's bare `Ack`/`Nack` and the other `_OK_`/`_E1_`/`_E2_` replies; `_CAL_` stage and error pushes (a malformed one raises), and which stages wait for the operator; the parameter dump reassembled from its 8-byte frames |

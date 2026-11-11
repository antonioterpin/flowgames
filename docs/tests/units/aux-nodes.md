# Auxiliary node tests

`tests/units/aux_nodes/` mirrors `src/flowgames/aux_nodes/`, the nodes
that sit between sensing and control rather than owning a device.

## Filter bank

`tests/units/aux_nodes/filter_bank/` covers the FlowGames filter-bank aux node.

| File | What it tests |
|---|---|
| `test_filter_bank_launcher.py` | Launcher configuration contracts: invalid `sampling_hz` rejection, periodic vs event mode selection, bounded recovery without catch-up publication after a stall, no spinning on past `run_start_time` in event mode, publish/log gating |
| `test_filter_bank_publisher.py` | Publisher behavior: event-mode publishing (including `None` outputs), episode start bootstrapping, stop-episode not resetting stateful filters, filter-reset commands recreating filters, optional readiness after fresh warmup inputs, validation before clearing state, and replacing pending warmup; `bootstrap_output`'s publish-retry loop -- retrying until the environment accepts, treating `True` and `None` alike, requiring every subscriber's future to accept, reporting progress on a fixed interval rather than once a retry, and skipping publication in timer mode; `_on_cmd`'s reset and invalid-command paths |

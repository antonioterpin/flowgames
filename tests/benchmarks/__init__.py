"""Performance benchmarks with a pass/fail threshold.

These are collected like ordinary tests but assert a *timing* budget
rather than a behavior, so they are auto-marked ``benchmark`` by path and
skipped unless selected -- a threshold measured on a loaded machine or
the wrong accelerator is noise, not a regression.

Each benchmark pins its own config under ``configs/`` so the workload it
measures cannot drift when an unrelated config is tuned.
"""

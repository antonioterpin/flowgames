"""Tests for the simulated water channel.

Covers the benchmark torque laws (resonant and factored drag) and their
designed optima, the RPC push/pull coupling the sim actuator and torque
sensor backends use (``test_rpc.py``, ``test_coupling.py``), and the
full multi-process pipeline (gating, routing, timing, stop-signal
termination), including the resonant law over the real TinyROS path.
"""

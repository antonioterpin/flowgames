"""Tests for the hardware load cell on the CAN bus.

The protocol is pure byte layout, so its tests need no adapter, fake bus
or thread. The driver runs against a fake node 108
(``tests/support/fake_load_cell.py``) on the fake Kvaser channel, and so
does the operator tool, with a scripted console in place of the terminal.
"""

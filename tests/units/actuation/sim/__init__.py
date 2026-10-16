"""Tests for simulated actuator behavior.

Covers command semantics (set/get speeds, shape validation, defensive
copying), and the simulated KSTX06plus's foil geometry, checked against
reference outputs from the hydrofoil repository
(``tests/support/kstx06plus_foil_reference.py``). The
controller is backend-independent and lives one level up, alongside
config validation.
"""

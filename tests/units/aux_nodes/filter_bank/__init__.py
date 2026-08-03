"""Unit tests for the FlowGames filter-bank aux node.

Covers the launcher (config validation, periodic vs event mode, publish
and log gating) and the publisher (event-mode publishing, episode
start/stop semantics, filter reset commands).
"""

"""Collection guards for tests that need optional project extras."""

import pytest


def require_stable_baselines3() -> None:
    """Skip the calling test module when the SB3 extra is unavailable."""
    for module in ("torch", "stable_baselines3"):
        pytest.importorskip(
            module, reason="Requires the stable-baselines3 extra"
        )

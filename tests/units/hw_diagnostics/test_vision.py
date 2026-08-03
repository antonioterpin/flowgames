"""Tests for optional dependencies in the vision hardware diagnostic.

The flow visualizations themselves live in ``flowgames.viewer.transforms``
(covered by ``tests/units/viewer/test_transforms.py``); this module only
tests the diagnostic's matplotlib boundary.
"""

import pytest

from tests.hw_diagnostics import vision


def test_matplotlib_guard_preserves_missing_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plotting reports how to install the unavailable optional dependency."""
    monkeypatch.setattr(vision, "plt", None)

    with pytest.raises(RuntimeError, match="install the 'dev' extra"):
        vision._require_matplotlib()

"""Tests for optional dependencies in the vision hardware diagnostic."""

import numpy as np
import pytest
from matplotlib.figure import Figure

from tests.hw_diagnostics import vision


def test_matplotlib_guard_preserves_missing_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plotting reports how to install the unavailable optional dependency."""
    monkeypatch.setattr(vision, "plt", None)

    with pytest.raises(RuntimeError, match="install the 'dev' extra"):
        vision._require_matplotlib()


def test_visualize_flow_uses_available_matplotlib() -> None:
    """The plotting boundary returns a headless Matplotlib figure."""
    flow = np.zeros((8, 8, 2), dtype=np.float32)

    figure = vision.visualize_flow(flow, step=2)

    assert isinstance(figure, Figure)
    vision._require_matplotlib().close(figure)

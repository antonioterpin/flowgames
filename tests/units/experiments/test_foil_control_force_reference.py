"""Force-reference aggregation uses every finite pair in the timed batch."""

import numpy as np
import pytest

from experiments.foil_control.setup_v1.metrics import force_reference_metrics


def test_reference_summarizes_all_finite_pairs() -> None:
    """Report means, population spreads and count under stable metric names."""
    samples = [[1.0, 2.0], [np.nan, 100.0], [3.0, 6.0], [9.0, np.inf]]
    assert force_reference_metrics(samples) == {
        "force_reference_n_readings": 2,
        "force_reference_lift_mn": 2.0,
        "force_reference_lift_std_mn": 1.0,
        "force_reference_drag_mn": 4.0,
        "force_reference_drag_std_mn": 2.0,
    }, "Both axes must use the same finite pairs from the whole batch"


@pytest.mark.parametrize("samples", [[], [[np.nan, 2.0]], [[1.0, np.inf]]])
def test_an_empty_reference_cannot_be_saved(samples: list) -> None:
    """No finite pair means no measured baseline."""
    with pytest.raises(ValueError, match="No finite force readings"):
        force_reference_metrics(samples)


@pytest.mark.parametrize("samples", [[1.0, 2.0], [[1.0, 2.0, 3.0]] * 2])
def test_malformed_readings_cannot_be_reinterpreted_as_pairs(
    samples: list,
) -> None:
    """Reject wrong-width samples even when flattening would produce pairs."""
    with pytest.raises(ValueError, match="lift/drag pairs"):
        force_reference_metrics(samples)

"""Tests for FlowGames' own filters (``flowgames.filters``).

``StdFilter`` is goggles' ``AverageFilter`` turned to spread: at each
sample, the population standard deviation of the last ``window_size``
samples, element by element, over the samples seen so far until the
window is full. Chained after a short ``AverageFilter``, it measures how
much a signal fluctuates now: the slow drift falls inside each window's
own mean, the fastest wiggles are averaged away first.
"""

from __future__ import annotations

import goggles as gg
import numpy as np
import pytest

from flowgames.filters import StdFilter


def _run(filter_: gg.filters.Filter, samples: list[float]) -> list[float]:
    """The filter's output after each sample, fed one at a time."""
    return [float(filter_(np.array(s, dtype=np.float64))) for s in samples]


def test_a_steady_signal_has_no_spread() -> None:
    """A constant gives 0 at every sample, the window full or not."""
    out = _run(StdFilter(4), [3.0] * 6)

    assert out == pytest.approx([0.0] * 6), f"No spread, got {out}"


def test_the_spread_of_the_last_window_size_samples() -> None:
    """[30, 40, 20, 30] spread 7.07; one more, 50, drops the first 30."""
    out = _run(StdFilter(4), [30.0, 40.0, 20.0, 30.0, 50.0])

    assert out[3] == pytest.approx(np.std([30, 40, 20, 30])), f"Got {out}"
    assert out[4] == pytest.approx(np.std([40, 20, 30, 50])), f"Got {out}"


def test_until_the_window_fills_it_spreads_the_samples_seen() -> None:
    """One sample spreads 0; two, 30 and 40, spread 5."""
    out = _run(StdFilter(100), [30.0, 40.0])

    assert out == pytest.approx([0.0, 5.0]), f"Got {out}"


def test_a_small_spread_on_a_large_value_is_exact() -> None:
    """-200 mN varying by a few mN: no precision lost to the large mean."""
    rng = np.random.default_rng(0)
    samples = list(-200.0 + rng.normal(0.0, 3.0, 300))

    out = _run(StdFilter(100), samples)

    assert out[-1] == pytest.approx(
        np.std(samples[-100:]), rel=1e-9
    ), f"The last 100 samples' spread, got {out[-1]}"


def test_each_element_is_spread_on_its_own() -> None:
    """Lift and drag together: each one's own spread."""
    filter_ = StdFilter(3)
    rows = [[1.0, 10.0], [2.0, 10.0], [4.0, 13.0]]

    outs = [filter_(np.array(row)) for row in rows]

    np.testing.assert_allclose(
        outs[-1], np.std(np.array(rows), axis=0), err_msg="Spread per element"
    )


def test_chained_after_a_short_average_it_measures_the_wiggles() -> None:
    """[AverageFilter(2), StdFilter(3)]: the spread of the averages."""
    samples = [0.0, 4.0, 2.0, 6.0, 4.0, 8.0]
    chain = gg.filters.create_concat_filter(
        [
            gg.filters.FilterConfig("AverageFilter", {"window_size": 2}),
            gg.filters.FilterConfig("StdFilter", {"window_size": 3}),
        ],
        available_filters={
            **gg.filters.AVAILABLE_FILTERS,
            "StdFilter": StdFilter,
        },
    )

    out = _run(chain, samples)

    averages = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert out[-1] == pytest.approx(
        np.std(averages[-3:])
    ), f"The last 3 averages' spread, got {out}"


def test_reset_starts_the_window_again() -> None:
    """After reset() the samples before it no longer count."""
    filter_ = StdFilter(4)
    _run(filter_, [0.0, 100.0])

    filter_.reset()

    assert _run(filter_, [5.0]) == [0.0], "A fresh window of one sample"


@pytest.mark.parametrize("window_size", [0, -1, 1.5])
def test_a_window_that_is_not_a_positive_count_is_refused(
    window_size: object,
) -> None:
    """As goggles' windowed filters refuse it."""
    with pytest.raises(ValueError, match="window_size"):
        StdFilter(window_size)  # type: ignore[arg-type]


def test_its_name_says_its_window() -> None:
    """For a filter chain's debug name."""
    assert (
        StdFilter(100, prefix="lift ").name == "lift StdFilter(100)"
    ), StdFilter(100).name

"""parse_sine validates the shared actuator sine parameters.

SineSpec and parse_sine are the single source of truth for the open-loop sine
fields (amp, bias, freq_hz) and the ``|amp| + |bias| <= 1`` normalization rule
shared by setup_v0 and setup_v1, so this pins that contract in one place.
"""

from __future__ import annotations

import pytest

from experiments.open_loop_optimization.common.sine import SineSpec, parse_sine


def test_parse_sine_resolves_valid_fields() -> None:
    """A complete, in-range sine dict parses to a SineSpec."""
    spec = parse_sine({"amp": 0.4, "bias": 0.1, "freq_hz": 1.0}, context="t")
    assert spec == SineSpec(
        amp=0.4, bias=0.1, freq_hz=1.0
    ), f"Valid sine fields must round-trip unchanged, got {spec}"


def test_parse_sine_rejects_missing_fields() -> None:
    """A missing sine field raises, naming the offending keys."""
    with pytest.raises(ValueError, match="missing sine parameters"):
        parse_sine({"amp": 0.4, "bias": 0.1}, context="t")


def test_parse_sine_enforces_amplitude_bias_normalisation() -> None:
    """``|amp| + |bias| > 1`` violates the actuator normalization."""
    with pytest.raises(ValueError, match=r"abs\(amp\) \+ abs\(bias\)"):
        parse_sine({"amp": 0.8, "bias": 0.5, "freq_hz": 1.0}, context="t")


def test_parse_sine_accepts_normalisation_boundary() -> None:
    """``|amp| + |bias| == 1`` is on the boundary and accepted (pins ``>``)."""
    spec = parse_sine({"amp": 0.6, "bias": 0.4, "freq_hz": 1.0}, context="t")
    assert spec == SineSpec(
        amp=0.6, bias=0.4, freq_hz=1.0
    ), f"The |amp|+|bias|==1 boundary must parse, got {spec}"


def test_parse_sine_rejects_negative_over_boundary() -> None:
    """A negative amp over the bound is rejected (pins ``abs()``)."""
    with pytest.raises(ValueError, match=r"abs\(amp\) \+ abs\(bias\)"):
        parse_sine({"amp": -0.8, "bias": 0.5, "freq_hz": 1.0}, context="t")


def test_parse_sine_contextualizes_non_numeric_field() -> None:
    """A non-numeric sine field raises, carrying the context label."""
    with pytest.raises(ValueError, match=r"t: non-numeric sine field 'amp'"):
        parse_sine({"amp": "abc", "bias": 0.1, "freq_hz": 1.0}, context="t")

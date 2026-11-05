"""parse_sine validates the shared actuator sine parameters.

SineSpec and parse_sine are the single source of truth for the open-loop sine
fields (amp, bias, freq_hz) and the ``|amp| + |bias| <= 1`` normalization rule
shared by setup_v0 and setup_v1, so this pins that contract in one place.
"""

from __future__ import annotations

import pytest

from experiments.shared.sine import SineSpec, parse_sine, parse_sines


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


@pytest.mark.parametrize("time_s", [0.0, 0.125, 1.0, 17.3])
def test_multidimensional_static_is_a_zero_amplitude_sine(
    time_s: float,
) -> None:
    """Hold each bias over time using the ordinary sinusoidal policy."""
    sines = parse_sines(
        {"amp": 0.0, "bias": [-0.8, 0.2, 0.75], "freq_hz": [0.0, 0.5, 2.0]},
        3,
        context="agent.sine",
    )
    assert [sine.value(time_s) for sine in sines] == [
        -0.8,
        0.2,
        0.75,
    ], "Zero amplitude holds each actuator's independent bias"


def test_each_dimension_uses_its_own_sine() -> None:
    """Sample independent amplitudes and frequencies with a shared bias."""
    sines = parse_sines(
        {"amp": [0.2, 0.4, 0.0], "bias": 0.1, "freq_hz": [1.0, 2.0, 3.0]},
        3,
        context="agent.sine",
    )
    assert [sine.value(0.25) for sine in sines] == pytest.approx(
        [0.3, 0.1, 0.1]
    ), "Sample each actuator's configured sinusoid"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amp", [0.1, 0.2]),
        ("freq_hz", [0.0, float("nan"), 1.0]),
        ("bias", [0.0, 2.0, 0.0]),
    ],
)
def test_multidimensional_sines_reject_invalid_actions(
    field: str, value: list[float]
) -> None:
    """Reject inconsistent dimensions and invalid per-actuator values."""
    with pytest.raises(ValueError, match=r"agent\.sine"):
        parse_sines(
            {"amp": 0.0, "bias": 0.0, "freq_hz": 0.0, field: value},
            3,
            context="agent.sine",
        )

"""Tests for the CAN plumbing shared by the Kvaser drivers.

Actuators and sensors on the same Kvaser bus share one vocabulary: the
bitrate names a YAML config uses, their canlib constants, and the frame
flags canlib sets. These tests pin that vocabulary in its shared home, so
every driver on the bus resolves a bitrate and reads a flag the same way.
"""

from types import SimpleNamespace

import pytest

from flowgames import can


@pytest.mark.parametrize("bitrate", list(can.CanBitrate))
def test_can_bitrate_enum_members_are_strings(bitrate: can.CanBitrate) -> None:
    """Every CanBitrate member is a string so it round-trips through YAML.

    YAML deserialises scalars as plain strings; requiring string
    compatibility means config files can use '1M' and the enum value
    compares equal.
    """
    assert isinstance(bitrate, str), (
        "CanBitrate members must be strings to survive YAML, got"
        f" {type(bitrate)}"
    )
    assert (
        can.CanBitrate(bitrate.value) is bitrate
    ), f"A bitrate must round-trip through its own value, got {bitrate!r}"


def test_to_canlib_bitrate_maps_each_rate_to_its_canlib_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each bitrate resolves to the canlib constant of the same rate."""
    constants = {
        f"canBITRATE_{bitrate.value}": index
        for index, bitrate in enumerate(can.CanBitrate)
    }
    monkeypatch.setattr(can, "_canlib", SimpleNamespace(**constants))

    for bitrate in can.CanBitrate:
        assert (
            can.to_canlib_bitrate(bitrate)
            == constants[f"canBITRATE_{bitrate.value}"]
        ), f"{bitrate.value} must resolve to canBITRATE_{bitrate.value}"


def test_to_canlib_bitrate_without_canlib_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the Kvaser driver a bitrate cannot be resolved."""
    monkeypatch.setattr(can, "_canlib", None)

    with pytest.raises(ImportError, match="canlib"):
        can.to_canlib_bitrate(can.CanBitrate.RATE_1M)


@pytest.mark.parametrize(
    ("flag", "value"),
    [("ERROR_FRAME_FLAG", 0x20), ("EXTENDED_ID_FLAG", 0x0004)],
)
def test_frame_flags_match_canlib(flag: str, value: int) -> None:
    """The flags equal canlib's MessageFlag values, usable without canlib."""
    assert (
        getattr(can, flag) == value
    ), f"{flag} must equal canlib's MessageFlag value {value:#x}"

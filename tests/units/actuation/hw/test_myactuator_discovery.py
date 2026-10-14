"""Tests for MyActuator channel discovery.

``detect_channel`` is the shared ``flowgames.can.detect_channels`` run on
this driver's canlib: it reports the usable Kvaser channels, physical ones
first so a caller taking the first entry does not land on a virtual
channel. The ordering rules and the no-channel diagnosis themselves are
tested in ``tests/units/test_can.py``.
"""

from tests.support.fake_canlib import VIRTUAL_CAP, FakeCanlib


def test_detect_channel_deprioritizes_virtual_channels(
    patched_canlib: FakeCanlib,
) -> None:
    """Virtual Kvaser channels are returned after physical ones.

    So a caller picking the first prefers a real interface. Channel
    indices are reported as strings.
    """
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    # Channel 0 virtual, channel 1 physical -> physical must come first. The
    # virtual marker lives in channel_cap; channel_flags is 0 on a closed
    # channel, so reading flags would (wrongly) call every channel physical.
    patched_canlib.channel_caps = [VIRTUAL_CAP, 0]
    ports = ActuatorMyActuator.detect_channel()
    assert ports, "detect_channel must list every usable channel."
    assert all(
        isinstance(p, str) for p in ports
    ), f"detect_channel must return channel indices as strings, got {ports!r}."
    assert ports[0] == "1", "The physical channel must be listed first."
    assert ports[-1] == "0", "The virtual channel must be listed last."

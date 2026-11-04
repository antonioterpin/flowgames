"""Primary-flow timestamp transport and per-stream camera freshness."""

from types import SimpleNamespace

import numpy as np
import pytest

from flowgames.vision import camera_launcher as module
from flowgames.vision.utils import _check_reference_flow


def test_reference_flow_keeps_units_and_rejects_old_epoch(monkeypatch):
    """Publish the exact physical field once, with no pre-episode packet."""
    fields = []
    metrics = []
    published = []
    monkeypatch.setattr(module.logging_state, "episode_start_time", 100.0)
    monkeypatch.setattr(module.logging_state, "episode_number", 3)
    monkeypatch.setattr(module, "log_payload", lambda **kw: fields.append(kw))
    monkeypatch.setattr(module, "log_value", lambda **kw: metrics.append(kw))
    publisher = SimpleNamespace(
        name="vision",
        config={"log_full_wandb": False},
        publish=lambda *a: published.append(a),
    )
    config = {
        "topic": "reference",
        "diagnostics": lambda p: {"sample": p[0, 1]},
    }
    flow = np.full((16, 16, 2), -2, np.float32)
    assert module._publish_reference_flow(
        publisher, flow, config, sequence=42, started_at=115
    ), "An active episode field must publish."
    packet = published[0][1]
    np.testing.assert_array_equal(packet[0], [15, 42])
    np.testing.assert_array_equal(packet[1:], -2)
    assert (
        fields[0]["prefix"] == "vision/reference_flow"
    ), "The payload logger adds the episode suffix to the base media key."
    assert fields[0]["wandb"] is False, "Honor local-only payload storage."
    assert (
        metrics[0]["value"] == 42
    ), "Diagnostics must describe this same pair."
    assert not module._publish_reference_flow(
        publisher, flow, config, sequence=41, started_at=99
    ), "Reject a field from before the current episode."
    monkeypatch.setattr(module.logging_state, "episode_start_time", None)
    assert not module._publish_reference_flow(
        publisher, flow, config, sequence=43, started_at=120
    ), "Do not publish during reset."
    monkeypatch.setattr(module.logging_state, "episode_start_time", 100.0)
    config.pop("diagnostics")
    assert module._publish_reference_flow(
        publisher, flow, config, sequence=44, started_at=121
    ), "Diagnostics are optional."


def test_image_stream_cannot_consume_a_pair_on_behalf_of_flow():
    """After a stall, flow still consumes a pair already used by images."""
    next_publish = {"image": 1.0, "flow": 1.01}
    last = {"image": 10, "flow": 9}
    assert module._fresh_due_streams(
        now=1.02, sequence=10, next_publish=next_publish, last_sequences=last
    ) == ["flow"], "Each stream owns its freshness cursor."
    last["flow"] = 10
    assert (
        module._fresh_due_streams(
            now=1.02,
            sequence=10,
            next_publish=next_publish,
            last_sequences=last,
        )
        == []
    ), "Never average a duplicate pair."


@pytest.mark.parametrize(
    ("reference", "active", "message"),
    [
        (42, True, "mapping"),
        ({"topic": "reference"}, False, "active"),
        ({"topic": "missing"}, True, "wired"),
        ({"topic": "flow"}, True, "separate"),
    ],
)
def test_reference_topic_validation(reference, active, message):
    """A stamped packet cannot replace a tensor or target an unwired topic."""
    with pytest.raises(ValueError, match=message):
        _check_reference_flow(
            {"reference_flow": reference, "flow_topic": "flow"},
            {"reference": [], "flow": []},
            active,
        )


def test_reference_flow_is_optional_and_uses_its_own_topic():
    """Existing streams stay valid, and the new packet has a separate topic."""
    _check_reference_flow({}, {}, False)
    _check_reference_flow(
        {"reference_flow": {"topic": "reference"}, "flow_topic": "flow"},
        {"reference": [], "flow": []},
        True,
    )

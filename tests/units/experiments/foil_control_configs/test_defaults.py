"""Foil propeller lifecycle routing."""

from __future__ import annotations

from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)

from .support import (
    _subscribers,
)


def test_the_propellers_publish_only_their_info() -> None:
    """The agent does not see the propellers: they publish no data topic."""
    published = NETWORK_CONFIG.get_publishers_for_node(Nodes.PROPELLERS)

    assert set(published) == {
        Topics.INFO
    }, f"The propellers must publish their info only, got {set(published)}"
    assert _subscribers(Nodes.PROPELLERS, Topics.INFO) == [
        (Nodes.ENV, "on_info")
    ], "The propellers' info must reach the environment"

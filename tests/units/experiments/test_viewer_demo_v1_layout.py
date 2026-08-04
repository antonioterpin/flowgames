"""Tests for the setup-v1 demo's config-driven motor layout.

The motor layout (cylinder table, propellers, RPM values) lives in
``configs/motors.yaml``; the components, the sine agent, and the viewer
panels all derive from it, so the same demo runs with any active cylinder
count (``--cylinders N``) and the configured propellers without code
changes.
"""

from __future__ import annotations

import pytest

import experiments.viewer_demo.setup_v1.components as v1


@pytest.mark.parametrize("cylinders", [1, 2, 3, 4, 6])
def test_layout_drives_node_agent_and_viewer(cylinders: int) -> None:
    """Every piece agrees with the layout for any active cylinder count."""
    motors = v1._load_motors(cylinders)
    expected_ids = motors["cylinder_ids"] + motors["propeller_ids"]
    n_motors = len(expected_ids)

    components = {
        comp.name: comp for comp in v1.build_components(cylinders=cylinders)
    }
    node = components[v1.MYACTUATOR].config
    assert (
        node["motor_ids"] == expected_ids
    ), "the node must drive the active cylinders plus the propellers"

    (agent,) = v1.build_agents(cylinders=cylinders)
    assert (
        agent.config["motor_ids"] == expected_ids
    ), "the agent must command exactly the node's motors"
    assert (
        len(agent.config["amp"])
        == len(agent.config["freq_hz"])
        == len(agent.config["bias"])
        == n_motors
    ), "per-motor parameters must cover every motor"
    n_cyl = len(motors["cylinder_ids"])
    assert all(
        a > 0 for a in agent.config["amp"][:n_cyl]
    ), "cylinders swing a sinusoid"
    assert all(
        a == 0 for a in agent.config["amp"][n_cyl:]
    ), "propellers hold a constant"
    assert all(
        b > 0 for b in agent.config["bias"][n_cyl:]
    ), "propellers hold a nonzero bias"

    viewer = v1.build_viewer_config(cylinders=cylinders)
    assert len(viewer["panels"]) == n_motors, "one panel per motor"
    names = [panel["name"] for panel in viewer["panels"]]
    assert names == [
        *(f"Cylinder {i}" for i in motors["cylinder_ids"]),
        *(f"Propeller {i}" for i in motors["propeller_ids"]),
    ], "panels are labeled by role and CAN id"
    for position, panel in enumerate(viewer["panels"]):
        commanded, feedback = panel["series"]
        assert (
            commanded["index"] == position
        ), "commanded reads the motor's position in the action array"
        assert (
            feedback["index"] == position
        ), "feedback reads the motor's position in the feedback array"
        assert feedback["scale"] == pytest.approx(
            1.0 / motors["max_rpm"]
        ), "feedback is scaled onto the commanded [-1, 1] axis"


def test_default_count_comes_from_the_config_file() -> None:
    """Without an override the active count is the configured value."""
    motors = v1._load_motors(None)
    (agent,) = v1.build_agents()

    assert len(agent.config["motor_ids"]) == len(motors["cylinder_ids"]) + len(
        motors["propeller_ids"]
    ), "the default layout must follow configs/motors.yaml"


@pytest.mark.parametrize("cylinders", [0, 7])
def test_out_of_range_cylinder_counts_are_rejected(cylinders: int) -> None:
    """The active count must stay within the installed cylinder table."""
    with pytest.raises(ValueError, match="cylinders"):
        v1._load_motors(cylinders)

"""Tests for the setup-v1 demo's config-driven motor layout.

The motor layout (cylinder table, propellers, RPM values) lives in
``configs/motors.yaml``; the components, the sine agent, and the viewer
panels all derive from it, so the same demo runs with any active cylinder
count (``--cylinders N``) -- or any explicit CAN ids
(``--cylinder-ids``/``--propeller-ids``) when the bus does not match the
table -- without code changes.
"""

from __future__ import annotations

import pytest

import experiments.viewer_demo.setup_v1.components as v1
from experiments.viewer_demo.setup_v1 import run as v1_run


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


def test_cylinder_id_override_replaces_the_table() -> None:
    """Explicit ids drive exactly those CAN ids, all of them active.

    The sinusoid frequencies are assigned to the given ids by position
    from the configured table, so an id override never changes the motion.
    """
    table = v1._load_motors(6)
    motors = v1._load_motors(None, cylinder_ids=[4, 6])

    assert motors["cylinder_ids"] == [4, 6], "the given ids replace the table"
    assert (
        motors["cylinder_freqs_hz"] == table["cylinder_freqs_hz"][:2]
    ), "frequencies are assigned by position, not by table row"

    components = {
        comp.name: comp for comp in v1.build_components(cylinder_ids=[4, 6])
    }
    node = components[v1.MYACTUATOR].config
    assert node["motor_ids"] == [
        4,
        6,
        *motors["propeller_ids"],
    ], "the node must drive the overridden ids plus the propellers"

    (agent,) = v1.build_agents(cylinder_ids=[4, 6])
    assert (
        agent.config["motor_ids"] == node["motor_ids"]
    ), "the agent must command exactly the node's motors"

    viewer = v1.build_viewer_config(cylinder_ids=[4, 6])
    names = [panel["name"] for panel in viewer["panels"]]
    assert names[:2] == [
        "Cylinder 4",
        "Cylinder 6",
    ], "panels are labeled with the overridden CAN ids"


def test_propeller_id_override_replaces_the_configured_pair() -> None:
    """Explicit propeller ids reach the node, the agent, and the viewer."""
    motors = v1._load_motors(None, propeller_ids=[21, 22, 23])
    assert motors["propeller_ids"] == [
        21,
        22,
        23,
    ], "the given ids replace the configured propellers"

    (agent,) = v1.build_agents(propeller_ids=[21, 22, 23])
    n_cyl = len(motors["cylinder_ids"])
    assert agent.config["motor_ids"][n_cyl:] == [
        21,
        22,
        23,
    ], "the agent must command the overridden propellers"
    assert all(
        b > 0 for b in agent.config["bias"][n_cyl:]
    ), "every overridden propeller holds the configured bias"

    viewer = v1.build_viewer_config(propeller_ids=[21, 22, 23])
    names = [panel["name"] for panel in viewer["panels"]]
    assert names[n_cyl:] == [
        "Propeller 21",
        "Propeller 22",
        "Propeller 23",
    ], "panels are labeled with the overridden CAN ids"


def test_cylinder_count_slices_the_overridden_ids() -> None:
    """--cylinders still selects the first N of an explicit id list."""
    motors = v1._load_motors(1, cylinder_ids=[4, 6])
    assert motors["cylinder_ids"] == [
        4
    ], "the count slices the overridden ids, first N"


def test_more_ids_than_configured_frequencies_are_rejected() -> None:
    """Each overridden cylinder needs a frequency from the table."""
    with pytest.raises(ValueError, match="frequencies"):
        v1._load_motors(None, cylinder_ids=[1, 2, 3, 4, 5, 6, 7])


@pytest.mark.parametrize(
    ("cylinder_ids", "propeller_ids"),
    [([4, 4], None), ([4, 19], None), (None, [19, 19]), ([5], [5, 20])],
)
def test_duplicate_driven_ids_are_rejected(
    cylinder_ids: list[int] | None, propeller_ids: list[int] | None
) -> None:
    """One node drives every motor, so the driven CAN ids must be unique."""
    with pytest.raises(ValueError, match="unique"):
        v1._load_motors(
            None, cylinder_ids=cylinder_ids, propeller_ids=propeller_ids
        )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--cylinder-ids", "2,5,7"], [2, 5, 7]),
        (["--propeller-ids", "21,22"], [21, 22]),
    ],
)
def test_run_parses_comma_separated_id_lists(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: list[int]
) -> None:
    """The CLI takes the id overrides as comma-separated lists."""
    monkeypatch.setattr("sys.argv", ["run", *argv])
    args = v1_run.parse_args()
    key = argv[0].removeprefix("--").replace("-", "_")
    assert (
        getattr(args, key) == expected
    ), "comma-separated ids must parse to an int list"


def test_run_rejects_a_malformed_id_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-integer id list fails argument parsing, not the demo."""
    monkeypatch.setattr("sys.argv", ["run", "--cylinder-ids", "2,x"])
    with pytest.raises(SystemExit):
        v1_run.parse_args()

"""Tests for the dashboard layout built from the config.

``_build_layout`` decides what renders: it drops actuators whose motor
list is empty (nothing configured, or the startup scan found nothing) so
no dead panel appears, buckets the remaining motors into the configured
id-range groups, and passes the scan's hidden ids through for the panel
note. What the environment then runs, and what status it reports, is
covered by ``test_dashboard_wiring.py`` and ``test_dashboard_poller.py``.
"""

from flowgames.dashboard import app


def test_layout_drops_actuators_without_motors() -> None:
    """An enabled actuator with no motors renders no panel at all."""
    layout = app._build_layout(
        {
            "actuators": [
                {"name": "myactuator", "enabled": True, "motors": []},
                {
                    "name": "maxon",
                    "enabled": True,
                    "motors": [{"id": 1, "label": "m"}],
                },
                {
                    "name": "apisqueen",
                    "enabled": False,
                    "motors": [{"id": 0, "label": "p"}],
                },
            ]
        }
    )
    assert [a["name"] for a in layout["actuators"]] == [
        "maxon"
    ], f"A motorless actuator must render no panel, got {layout['actuators']}"


def test_layout_passes_hidden_ids_through() -> None:
    """The scan's hidden ids reach the template for the panel note."""
    layout = app._build_layout(
        {
            "actuators": [
                {
                    "name": "myactuator",
                    "enabled": True,
                    "motors": [{"id": 11, "label": "p11"}],
                    "hidden_ids": [1, 2],
                }
            ]
        }
    )
    assert layout["actuators"][0]["hidden_ids"] == [
        1,
        2,
    ], f"Hidden ids must reach the template, got {layout['actuators'][0]}"


def test_layout_groups_motors_by_id_ranges() -> None:
    """Groups bucket motors by id range; leftovers land in "other"."""
    layout = app._build_layout(
        {
            "actuators": [
                {
                    "name": "myactuator",
                    "enabled": True,
                    "groups": [
                        {
                            "label": "cylinders",
                            "motor_label": "cylinder",
                            "min": 1,
                            "max": 18,
                        },
                        {
                            "label": "propellers",
                            "motor_label": "propeller",
                            "min": 19,
                            "max": 24,
                        },
                        {
                            "label": "seeding device",
                            "motor_label": "seeding",
                            "min": 25,
                            "max": 30,
                        },
                    ],
                    "motors": [
                        {"id": 31, "label": "motor 31"},
                        {"id": 2, "label": "cylinder 2"},
                        {"id": 19, "label": "propeller 19"},
                        {"id": 26, "label": "seeding 26"},
                        {"id": 1, "label": "cylinder 1"},
                    ],
                }
            ]
        }
    )
    groups = layout["actuators"][0]["groups"]
    assert [g["label"] for g in groups] == [
        "cylinders",
        "propellers",
        "seeding device",
        "other",
    ], f"Groups must follow the configured id ranges, leftovers last: {groups}"
    # Sorted by id within each group.
    assert [[m["id"] for m in g["motors"]] for g in groups] == [
        [1, 2],
        [19],
        [26],
        [31],
    ], f"Each group must hold the motors its id range covers: {groups}"


def test_layout_drops_empty_groups() -> None:
    """A group whose id range caught no motor renders no section."""
    layout = app._build_layout(
        {
            "actuators": [
                {
                    "name": "myactuator",
                    "enabled": True,
                    "groups": [
                        {"label": "cylinders", "min": 1, "max": 18},
                        {"label": "propellers", "min": 19, "max": 24},
                    ],
                    "motors": [{"id": 3, "label": "cylinder 3"}],
                }
            ]
        }
    )
    groups = layout["actuators"][0]["groups"]
    assert [g["label"] for g in groups] == [
        "cylinders"
    ], f"A group whose range caught no motor must be dropped, got {groups}"


def test_layout_without_groups_yields_one_unlabeled_group() -> None:
    """Actuators with no groups render a single flat grid (no heading)."""
    motors = [{"id": 0, "label": "propeller A"}, {"id": 1, "label": "b"}]
    layout = app._build_layout(
        {
            "actuators": [
                {"name": "apisqueen", "enabled": True, "motors": motors}
            ]
        }
    )
    assert layout["actuators"][0]["groups"] == [
        {"label": None, "motors": motors}
    ], "Without groups the panel is a single unlabeled grid."

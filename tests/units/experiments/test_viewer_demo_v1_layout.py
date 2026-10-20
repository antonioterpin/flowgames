"""Tests for the setup-v1 demo's config-driven motor layout.

The motor layout (cylinder table, propellers, RPM values) lives in
``configs/motors.yaml``; the components, the sine agent, and the viewer
panels all derive from it, so the same demo runs with any active cylinder
count (``--cylinders N``) -- or any explicit CAN ids
(``--cylinder-ids``/``--propeller-ids``) when the bus does not match the
table -- without code changes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import experiments.viewer_demo.setup_v1.components as v1
from experiments.viewer_demo.setup_v1 import run as v1_run
from experiments.viewer_demo.setup_v1 import run_one as v1_run_one


@pytest.fixture
def motor_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise scalable layouts independently of the installed bench."""
    load = v1.gg.load_configuration

    def load_layout(path: str):
        config = load(path)
        if Path(path).name == "motors.yaml":
            config = dict(config)
            config.update(
                cylinder_ids=[1, 2, 3, 4, 5, 6],
                cylinder_freqs_hz=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                cylinders=3,
                propeller_ids=[19, 20],
                propeller_bias_rpms=[300.0, -300.0],
            )
        return config

    monkeypatch.setattr(v1.gg, "load_configuration", load_layout)


@pytest.mark.parametrize("cylinders", [1, 2, 3, 4, 6])
@pytest.mark.usefixtures("motor_layout")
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
    assert agent.config["bias"][n_cyl:] == pytest.approx(
        [rpm / motors["max_rpm"] for rpm in motors["propeller_bias_rpms"]]
    ), "propellers preserve each configured speed and direction"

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


@pytest.mark.usefixtures("motor_layout")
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
    motors = v1._load_motors(None, propeller_ids=[21, 22])
    assert motors["propeller_ids"] == [
        21,
        22,
    ], "the given ids replace the configured propellers"

    (agent,) = v1.build_agents(propeller_ids=[21, 22])
    n_cyl = len(motors["cylinder_ids"])
    assert agent.config["motor_ids"][n_cyl:] == [
        21,
        22,
    ], "the agent must command the overridden propellers"
    assert agent.config["bias"][n_cyl:] == pytest.approx(
        [rpm / motors["max_rpm"] for rpm in motors["propeller_bias_rpms"]]
    ), "overridden propellers preserve their configured speed and direction"

    viewer = v1.build_viewer_config(propeller_ids=[21, 22])
    names = [panel["name"] for panel in viewer["panels"]]
    assert names[n_cyl:] == [
        "Propeller 21",
        "Propeller 22",
    ], "panels are labeled with the overridden CAN ids"


def test_propeller_count_requires_matching_speed_settings() -> None:
    """An override cannot silently assign missing per-propeller speeds."""
    with pytest.raises(ValueError, match="one speed per propeller"):
        v1.build_agents(propeller_ids=[21, 22, 23])


@pytest.mark.usefixtures("motor_layout")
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
@pytest.mark.usefixtures("motor_layout")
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
    args = v1_run.legacy_overrides(argv)
    key = argv[0].removeprefix("--").replace("-", "_")
    assert args == [
        f"{key}={expected}"
    ], "comma-separated ids must parse to an int list"


def test_run_rejects_a_malformed_id_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-integer id list fails argument parsing, not the demo."""
    monkeypatch.setattr("sys.argv", ["run", "--cylinder-ids", "2,x"])
    with pytest.raises(SystemExit):
        v1_run.legacy_overrides(["--cylinder-ids", "2,x"])


@pytest.mark.parametrize("amplitudes", [150.0, [70.0, 140.0, 210.0]])
def test_independent_cylinder_amplitudes_follow_active_motor_order(
    amplitudes: float | list[float],
) -> None:
    """Scalar amplitudes broadcast; lists follow the active cylinder table."""
    layout = dict(v1.gg.load_configuration(str(v1._CFG_DIR / "motors.yaml")))
    layout.update(
        cylinder_ids=[3, 5, 7],
        cylinder_freqs_hz=[0.5, 1.0, 1.5],
        cylinders=3,
        cylinder_sine_rpm=amplitudes,
    )
    (agent,) = v1.build_agents(cylinders=2, motor_config=layout)
    expected = (
        [150.0, 150.0]
        if isinstance(amplitudes, (int, float))
        else amplitudes[:2]
    )
    assert agent.config["amp"] == pytest.approx(
        [rpm / layout["max_rpm"] for rpm in expected] + [0.0, 0.0]
    ), "Each active cylinder must retain its own normalized amplitude"
    assert agent.config["motor_ids"][:2] == [
        3,
        5,
    ], "Amplitudes follow motor order"
    assert agent.config["freq_hz"][:2] == [
        0.5,
        1.0,
    ], "Frequencies follow the same order"


def test_cylinder_amplitude_list_requires_one_entry_per_table_row() -> None:
    """Missing cylinder amplitudes must fail before assembling the demo."""
    layout = dict(v1.gg.load_configuration(str(v1._CFG_DIR / "motors.yaml")))
    layout.update(
        cylinder_ids=[3, 5],
        cylinder_freqs_hz=[0.5, 1.0],
        cylinders=2,
        cylinder_sine_rpm=[70.0],
    )
    with pytest.raises(ValueError, match="cylinder_sine_rpm"):
        v1.build_components(motor_config=layout)


def test_hydra_overrides_drive_the_resolved_motor_layout() -> None:
    """Hydra list overrides reach the motor node, agent, and viewer together."""
    v1_run.register_config()
    with initialize_config_dir(
        version_base=None, config_dir=str(v1._CFG_DIR.resolve())
    ):
        cfg = compose(
            config_name="viewer_demo_v1",
            overrides=[
                "motors.cylinder_ids=[3,5]",
                "motors.cylinder_freqs_hz=[0.5,1.5]",
                "motors.cylinder_sine_rpm=[70,140]",
                "motors.cylinders=2",
                "motors.propeller_bias_rpms=[200,-100]",
            ],
        )
    motors = cast(
        dict[str, Any], OmegaConf.to_container(cfg.motors, resolve=True)
    )
    (agent,) = v1.build_agents(motor_config=motors)
    node = v1.build_components(motor_config=motors)[1]
    viewer = v1.build_viewer_config(motor_config=motors)
    assert (
        agent.config["motor_ids"] == node.config["motor_ids"]
    ), "One resolved layout must drive every component"
    assert agent.config["amp"] == pytest.approx(
        [0.2, 0.4, 0, 0]
    ), "Hydra must preserve per-cylinder amplitudes"
    assert agent.config["bias"] == pytest.approx(
        [0, 0, 200 / 350, -100 / 350]
    ), "Hydra must preserve signed propeller biases"
    assert (
        len(viewer["panels"]) == 4
    ), "Viewer panels follow the overridden motor table"


def test_hydra_sweep_dispatches_each_bounded_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A real Hydra sweep resolves each amplitude into its own child job."""
    jobs = []
    monkeypatch.setattr(
        v1_run,
        "run_resolved_config",
        lambda cfg, **kwargs: jobs.append(
            (OmegaConf.to_container(cfg), kwargs)
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run",
            "-m",
            "motors.cylinder_sine_rpm=70,140",
            "n_episodes=1",
            "max_steps_per_episode=2",
            f"hydra.sweep.dir={tmp_path}",
        ],
    )
    v1_run.main()
    assert [cfg["motors"]["cylinder_sine_rpm"] for cfg, _ in jobs] == [
        70,
        140,
    ], "Every sweep value must reach a separate job"
    assert all(
        cfg["_hydra_multirun"] for cfg, _ in jobs
    ), "Each child must know it belongs to a sweep"
    assert (
        len({cfg["_run_name"] for cfg, _ in jobs}) == 2
    ), "Sweep jobs must not share a results directory"
    assert all(
        kwargs["grace_s"] >= 60 for _, kwargs in jobs
    ), "Isolation must preserve the demo's teardown budget"
    assert all(
        len(kwargs["port_env_vars"]) == 4 for _, kwargs in jobs
    ), "All four runtime TCP endpoints must get isolated ports"


@pytest.mark.parametrize("stop", [None, 0, -1, float("inf")])
def test_hydra_sweep_rejects_an_unbounded_job(
    monkeypatch: pytest.MonkeyPatch,
    stop: float | None,
) -> None:
    """A sweep may not launch a job that cannot finish on its own."""
    jobs = []
    monkeypatch.setattr(v1_run, "_is_multirun", lambda: True)
    monkeypatch.setattr(
        v1_run, "run_resolved_config", lambda *args, **kwargs: jobs.append(args)
    )
    with pytest.raises(ValueError, match="finite"):
        v1_run.dispatch.__wrapped__(OmegaConf.create({"timing_test": stop}))
    assert not jobs, "An unbounded sweep must fail before spawning a child"


def test_legacy_cli_and_hydra_overrides_compose_without_hardware() -> None:
    """Existing flags and new Hydra overrides share the actual module CLI."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.viewer_demo.setup_v1.run",
            "--viewer",
            "--cylinder-ids",
            "3,5",
            "--cylinders",
            "2",
            "--topic-hz",
            "100",
            "motors.cylinder_freqs_hz=[0.5,1.5]",
            "motors.cylinder_sine_rpm=[70,140]",
            "--cfg",
            "job",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (
        result.returncode == 0
    ), f"Config-only CLI must compose without opening devices: {result.stderr}"
    config = OmegaConf.create(result.stdout)
    assert config.viewer, "The legacy viewer flag must keep its meaning"
    assert config.topic_hz == 100, "The legacy rate flag must keep its meaning"
    assert list(config.cylinder_ids) == [
        3,
        5,
    ], "Legacy CAN ID overrides must survive composition"
    assert list(config.motors.cylinder_sine_rpm) == [
        70,
        140,
    ], "Native Hydra lists must survive composition"


@pytest.mark.parametrize("timing_ok", [True, False])
def test_resolved_child_uses_job_ports_layout_and_timing_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    timing_ok: bool,
) -> None:
    """A resolved child preserves its job wiring and reports failed timing."""
    layout = dict(v1.gg.load_configuration(str(v1._CFG_DIR / "motors.yaml")))
    layout.update(
        cylinder_ids=[3, 5],
        cylinder_freqs_hz=[0.5, 1.5],
        cylinders=2,
        cylinder_sine_rpm=[70, 140],
    )
    monkeypatch.setenv(v1.ENV_PORT_ENV, "21000")
    monkeypatch.setenv(v1.MYACTUATOR_PORT_ENV, "21001")
    monkeypatch.setenv(v1.VISION_PORT_ENV, "21002")
    monkeypatch.setenv(v1.AGENT_RPC_PORT_ENV, "21003")
    calls: list[Any] = []

    def run_demo(components, agents, **kwargs):
        calls.append((components, agents, kwargs))
        return tmp_path

    monkeypatch.setattr(v1_run_one, "run_demo", run_demo)
    monkeypatch.setattr(
        v1_run_one,
        "check_timing",
        lambda *args, **kwargs: [SimpleNamespace(ok=timing_ok)],
    )
    monkeypatch.setattr(v1_run_one, "format_report", lambda _: "timing report")
    path = tmp_path / "resolved.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "motors": layout,
                "viewer": True,
                "viewer_port": 9930,
                "topic_hz": 100,
                "timing_test": 0.5,
                "n_episodes": 1,
                "max_steps_per_episode": 10,
                "_run_name": "sweep_2",
            }
        ),
        path,
    )
    if timing_ok:
        v1_run_one.run_config_file(str(path))
    else:
        with pytest.raises(SystemExit, match="1"):
            v1_run_one.run_config_file(str(path))
    components, agents, kwargs = calls[0]
    assert [c.port for c in components] == [
        21002,
        21001,
    ], "Component ports must come from the isolated child environment"
    assert kwargs["env_port"] == 21000, "Environment uses its allocated port"
    assert (
        kwargs["agent_rpc_port"] == 21003
    ), "Agent RPC uses its allocated port"
    assert agents[0].config["amp"] == pytest.approx(
        [0.2, 0.4, 0, 0]
    ), "Resolved amplitudes must reach the real assembly path"
    assert (
        kwargs["viewer_config"]["port"] == 9930
    ), "Explicit viewer port reaches the viewer"
    assert (
        kwargs["training_run_name"] == "sweep_2"
    ), "Jobs retain their separate results directory"
    assert (
        kwargs["max_episodes"] == 1
    ), "The episode bound reaches the environment"
    assert (
        kwargs["max_steps_per_episode"] == 10
    ), "The step bound reaches the environment"
    assert (
        kwargs["run_seconds"] == 0.5
    ), "The timing-test duration reaches the environment"


@pytest.mark.parametrize(
    ("overrides", "ids", "frequencies", "amplitudes"),
    [
        (
            [
                "motors.cylinder_ids=[1,2,3,4,5,6]",
                "motors.cylinder_freqs_hz=[0.5,0.6,0.7,0.8,0.9,1.0]",
                "motors.cylinders=6",
            ],
            [1, 2, 3, 4, 5, 6],
            [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            [150] * 6,
        ),
        (
            [
                "motors.cylinder_ids=[4,6]",
                "motors.cylinder_freqs_hz=[0.5,1.0]",
                "motors.cylinder_sine_rpm=[70,140]",
                "motors.cylinders=2",
            ],
            [4, 6],
            [0.5, 1.0],
            [70, 140],
        ),
    ],
)
def test_review_examples_configure_layout_through_hydra(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    overrides: list[str],
    ids: list[int],
    frequencies: list[float],
    amplitudes: list[float],
) -> None:
    """Both reviewed layouts compose and assemble without editing bench YAML."""
    calls = []
    bench_file = v1._CFG_DIR / "motors.yaml"
    before = bench_file.read_bytes()

    def dispatch_child(cfg, **kwargs):
        # Exercise the same serialized config boundary as the isolated runner.
        path = tmp_path / "resolved.yaml"
        OmegaConf.save(cfg, path)
        v1_run_one.run_config_file(str(path))

    monkeypatch.setattr(v1_run, "run_resolved_config", dispatch_child)
    monkeypatch.setattr(
        v1_run_one,
        "run_demo",
        lambda components, agents, **kwargs: calls.append(
            (components, agents, kwargs)
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            *overrides,
            "motors.propeller_ids=[21,22]",
            "motors.propeller_bias_rpms=[200,-100]",
            "viewer=true",
            "topic_hz=100",
            "n_episodes=1",
            "max_steps_per_episode=2",
            f"hydra.run.dir={tmp_path / 'hydra'}",
        ],
    )
    v1_run.main()
    components, agents, options = calls[0]
    expected_ids = [*ids, 21, 22]
    assert (
        components[1].config["motor_ids"] == expected_ids
    ), "Hydra IDs must reach the motor node"
    assert (
        agents[0].config["motor_ids"] == expected_ids
    ), "The agent must command the same resolved layout"
    assert agents[0].config["freq_hz"] == [
        *frequencies,
        0,
        0,
    ], "Hydra frequencies must cover the requested cylinders"
    assert agents[0].config["amp"] == pytest.approx(
        [*[rpm / 350 for rpm in amplitudes], 0, 0]
    ), "Hydra must preserve scalar and independent amplitudes"
    assert agents[0].config["bias"] == pytest.approx(
        [*[0] * len(ids), 200 / 350, -100 / 350]
    ), "Signed propeller biases must survive composition"
    assert len(options["viewer_config"]["panels"]) == len(
        expected_ids
    ), "The viewer must follow the resolved motor layout"
    assert (
        bench_file.read_bytes() == before
    ), "Hydra overrides must leave the bench configuration untouched"


@pytest.mark.parametrize("multirun", [False, True])
def test_hydra_dispatch_reaches_real_isolated_children(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    multirun: bool,
) -> None:
    """A single job and a sweep must work with the actual shared runner API."""
    probe = tmp_path / "viewer_dispatch_probe.py"
    probe.write_text(
        "import json, os, pathlib, sys\n"
        "from omegaconf import OmegaConf\n"
        "config = OmegaConf.to_container(\n"
        "    OmegaConf.load(sys.argv[1]), resolve=True)\n"
        "report = {'config': config, 'pid': os.getpid(), 'pgid': os.getpgrp(), "
        "'socket': os.environ['GOGGLES_SOCKET'], 'ports': "
        "{k: v for k, v in os.environ.items()\n"
        " if k.startswith('FLOWGAMES_VIEWER_V1_')}}\n"
        f"directory = pathlib.Path({str(tmp_path)!r})\n"
        "output = directory / f'child-{os.getpid()}.json'\n"
        "output.write_text(json.dumps(report))\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    # Replace only the device-running entry point. Keep Hydra, config
    # serialization, spawning, and the shared runner's signature real.
    monkeypatch.setattr(v1_run, "_RUN_ONE_MODULE", probe.stem)
    argv = [
        "run",
        *(["-m"] if multirun else []),
        "n_episodes=1",
        "max_steps_per_episode=2",
    ]
    if multirun:
        argv += [
            "motors.cylinder_sine_rpm=70,140",
            f"hydra.sweep.dir={tmp_path / 'sweep'}",
        ]
    else:
        argv += [
            "motors.cylinder_sine_rpm=70",
            f"hydra.run.dir={tmp_path / 'single'}",
        ]
    monkeypatch.setattr(sys, "argv", argv)

    v1_run.main()

    reports = [
        json.loads(path.read_text()) for path in tmp_path.glob("child-*.json")
    ]
    expected = [70, 140] if multirun else [70]
    assert (
        sorted(r["config"]["motors"]["cylinder_sine_rpm"] for r in reports)
        == expected
    ), "Every Hydra job must reach a real child with its resolved amplitude"
    for report in reports:
        assert (
            report["pid"] != os.getpid()
        ), "The demo must run outside the dispatcher"
        assert (
            report["pgid"] == report["pid"]
        ), "Each child must lead its own isolated group"
        assert (
            len(set(report["ports"].values())) == 4
        ), "The child must receive four distinct runtime ports"
        assert (
            report["config"]["n_episodes"] == 1
        ), "The finite episode bound must survive serialization"
        assert (
            report["config"]["max_steps_per_episode"] == 2
        ), "The finite step bound must survive serialization"
    assert len({r["socket"] for r in reports}) == len(
        expected
    ), "Sweep jobs must receive separate runtime sockets"
    assert len({r["config"]["_run_name"] for r in reports}) == len(
        expected
    ), "Sweep jobs must receive separate results directories"

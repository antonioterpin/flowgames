"""``viewer=true`` puts the browser viewer on an open_loop_optimization trial.

A trial's environment already holds every signal the viewer shows: it caches
the measurements it subscribes to and the actions it dispatches. So the
viewer joins as one more agent -- async on obs and actions, never acting --
and the trial network gains no node and no connection. These tests pin that
wiring, and check that each setup's panels only name topics its environment
can actually serve (a panel on any other topic would stay empty for the whole
sweep).
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf
from tinyros import TinyNetworkConfig

import experiments.open_loop_optimization.shared.run_one as run_one_module
from experiments.open_loop_optimization.setup_v0 import build_config as v0
from experiments.open_loop_optimization.setup_v0.configs.network import (
    NETWORK_CONFIG as V0_NETWORK,
)
from experiments.open_loop_optimization.setup_v0.configs.network import (
    Nodes as V0Nodes,
)
from experiments.open_loop_optimization.setup_v1 import base_configs as v1
from experiments.open_loop_optimization.setup_v1.configs.network import (
    NETWORK_CONFIG as V1_NETWORK,
)
from experiments.open_loop_optimization.setup_v1.configs.network import (
    Nodes as V1Nodes,
)
from experiments.open_loop_optimization.setup_v1.configs.network import (
    Topics as V1Topics,
)
from experiments.open_loop_optimization.shared.run_one import (
    AgentServerConstants,
    run_trial,
)
from experiments.shared.viewer import VIEWER_AGENT_ID
from flowgames.viewer.app import build_stream_config

_VIEWER_TOPIC = "torque.filtered"


def _teams(module: Any, preset: str) -> list[Any]:
    """Resolve a shipped team preset through its setup's resolver."""
    path = pathlib.Path(module.__file__).parent / "configs" / "teams" / preset
    loaded = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    assert isinstance(loaded, dict), f"{preset}: expected a mapping"
    return module.teams_from_config(loaded["teams"])


def _panel_topics(viewer_config: dict[str, Any]) -> set[str]:
    """Every bus topic the config plots, read the way the viewer reads it."""
    return build_stream_config(viewer_config).topics


def _env_topics(network: TinyNetworkConfig, env_node: str) -> set[str]:
    """Topics the environment caches: what it subscribes to, plus its own."""
    return set(network.get_subscribers_for_node(env_node)) | set(
        network.get_publishers_for_node(env_node)
    )


@pytest.mark.parametrize(
    ("module", "preset", "network", "env_node"),
    [
        (v0, "motor_and_prop.yaml", V0_NETWORK, V0Nodes.ENV),
        (v1, "cyl3_vs_prop3.yaml", V1_NETWORK, V1Nodes.ENV),
    ],
    ids=["setup_v0", "setup_v1"],
)
def test_panels_only_plot_topics_the_env_serves(
    module: Any, preset: str, network: TinyNetworkConfig, env_node: str
) -> None:
    """Every panel topic is one the trial's environment holds.

    The viewer reads through ``get_obs``, so a panel may only name a topic
    the environment subscribes to (a measurement) or publishes itself (an
    agent action it caches as it dispatches it). Anything else is delivered
    by nobody and plots an empty panel for the whole sweep. The topics are
    read through ``build_stream_config``, the viewer's own parser, so a
    panel with an unknown series kind fails here too.

    Args:
        module: The setup's config factory module.
        preset: Team preset the viewer config is built for.
        network: The setup's tiny network config.
        env_node: Name of the environment node in that network.
    """
    viewer_config = module.build_viewer_config(_teams(module, preset))

    topics = _panel_topics(viewer_config)
    assert topics, f"{module.__name__}: the viewer config plots nothing"
    served = _env_topics(network, env_node)
    assert topics <= served, (
        f"{module.__name__}: panels plot topics the env never holds: "
        f"{sorted(topics - served)}"
    )


def test_v1_panels_follow_the_actuator_motor_order() -> None:
    """v1 indexes each motor panel like the actuator's feedback array.

    The motors node publishes one speed array covering every team's motors
    in the order it was configured with, so panel *i* must name the motor at
    index *i* of that same list -- otherwise each panel plots a neighbour.
    """
    teams = _teams(v1, "cyl3_vs_prop3.yaml")
    process_configs, _, _, _ = v1.build_base_configs(teams)
    motor_ids = process_configs[V1Nodes.MOTORS]["config"]["motor_ids"]

    panels = [
        panel
        for panel in v1.build_viewer_config(teams)["panels"]
        if any(s["topic"] == V1Topics.MOTOR_SPEED for s in panel["series"])
    ]

    assert len(panels) == len(
        motor_ids
    ), f"expected one speed panel per motor, got {len(panels)}"
    for index, (panel, motor_id) in enumerate(zip(panels, motor_ids)):
        for series in panel["series"]:
            assert series["index"] == index, (
                f"panel '{panel['name']}' reads index {series['index']} for "
                f"'{series['label']}'; every series must read index {index}"
            )
        assert str(motor_id) in panel["name"], (
            f"panel '{panel['name']}' plots index {index}, which is motor "
            f"{motor_id}; the name must say so"
        )


def _labels(panel: dict[str, Any]) -> list[str]:
    """The series labels of one panel, in plotting order."""
    return [series["label"] for series in panel["series"]]


def _motor_panels(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The v1 panels that plot a motor (i.e. not the torque panel)."""
    return [
        panel
        for panel in config["panels"]
        if any(s["topic"] == V1Topics.MOTOR_SPEED for s in panel["series"])
    ]


def test_v1_overlays_the_command_only_when_it_is_attributable() -> None:
    """v1 plots the command against the feedback where one team commands.

    Every team publishes to the same motors action topic, so the value the
    environment caches belongs to whichever team wrote last, in that team's
    own motor order. With one team that is unambiguous and the command is
    overlaid; with two it is not, and plotting it would draw another team's
    motor on this motor's panel.
    """
    solo = _teams(v1, "cyl1_solo.yaml")[:1]
    for panel in _motor_panels(v1.build_viewer_config(solo)):
        assert _labels(panel) == [
            "commanded",
            "measured",
        ], f"one team: panel '{panel['name']}' must overlay both series"

    two_teams = _teams(v1, "cyl3_vs_prop3.yaml")
    for panel in _motor_panels(v1.build_viewer_config(two_teams)):
        assert _labels(panel) == [
            "measured"
        ], f"two teams: panel '{panel['name']}' must plot the feedback alone"


def test_v0_overlays_the_cylinder_command_on_its_measured_speed() -> None:
    """v0's cylinder panel carries both series on one RPM axis.

    The cylinder has its own action topic and reports RPM, so the command
    is always attributable: it is scaled up by the motor's RPM cap to meet
    the measured speed. The propellers plot their command alone -- their
    ESC publishes no feedback for this experiment.
    """
    teams = _teams(v0, "motor_and_prop.yaml")
    panels = {
        panel["name"]: panel
        for panel in v0.build_viewer_config(teams)["panels"]
    }

    cylinder = panels["Cylinder"]
    assert _labels(cylinder) == [
        "commanded",
        "measured",
    ], "the cylinder panel must overlay the command on the measurement"
    commanded, measured = cylinder["series"]
    process_configs, _, _, _ = v0.build_base_configs(teams)
    max_rpm = float(
        process_configs[V0Nodes.MOTOR]["config"]["max_actuation_speed"]
    )
    assert commanded["scale"] == pytest.approx(max_rpm), (
        "the normalized command must be scaled by the cap the actuator node "
        f"runs with ({max_rpm} RPM) to land on the measured speed's axis"
    )
    assert measured["scale"] > 0, "the measurement needs a positive scale"
    assert _labels(panels["Propellers"]) == [
        f"prop {i}" for i in range(3)
    ], "the propellers plot their three commands and no feedback"


def test_v0_panels_follow_the_teams_the_trial_runs() -> None:
    """A team the preset leaves out contributes no panel."""
    motor_only = _teams(v0, "motor_only.yaml")
    names = [p["name"] for p in v0.build_viewer_config(motor_only)["panels"]]
    assert (
        "Propellers" not in names
    ), f"a motor-only trial must not draw a propeller panel, got {names}"
    assert (
        "Cylinder" in names
    ), f"the cylinder it does run must show, got {names}"


class _FakeEnv:
    """Stand-in for ``FlowGamesEnvironment`` that records how it was wired."""

    kwargs: ClassVar[dict[str, Any]] = {}

    def __init__(self, **kwargs: Any) -> None:
        """Record the wiring the trial assembled."""
        type(self).kwargs.update(kwargs)

    def setup(self) -> None:
        """No-op: nothing is launched."""

    def wait_for_shutdown(self) -> bool:
        """Report a clean shutdown so the trial takes its success path."""
        return True

    def request_shutdown(self, **_: Any) -> None:
        """No-op: nothing is running."""


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> type[_FakeEnv]:
    """A fresh recording env, installed in place of the real one."""

    class _Fresh(_FakeEnv):
        kwargs: ClassVar[dict[str, Any]] = {}

    monkeypatch.setattr(run_one_module, "FlowGamesEnvironment", _Fresh)
    monkeypatch.setattr(
        run_one_module.gg,
        "finish",
        lambda timeout=None, wait_for_host=True: None,
    )
    return _Fresh


def _trial_cfg(tmp_path: pathlib.Path, *, viewer: bool) -> str:
    """Write a one-team trial config with the viewer on or off."""
    path = tmp_path / "trial.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "teams": {"motor": {"reward": "zero_reward"}},
                "n_episodes": 1,
                "max_steps_per_episode": 5,
                "viewer": viewer,
            }
        ),
        path,
    )
    return str(path)


def _run(
    cfg_path: str,
    *,
    build_viewer_config: Callable[[list[Any]], dict[str, Any]] | None,
) -> None:
    """Run a trial whose base configs and teams are stubs."""
    run_trial(
        cfg_path=cfg_path,
        experiment_name="open_loop_optimization",
        run_name_prefix="olo",
        network_config=MagicMock(),
        agent_server=AgentServerConstants(
            env_agent_rpc_port=2222,
            env_agent_server_name="olo",
            sync_actions=True,
            sync_obs=True,
        ),
        build_base_configs=lambda _teams: (
            {},
            {"env_node_name": "env"},
            {},
            {"zero_reward": lambda _aid: (lambda _state: 0.0)},
        ),
        teams_from_config=lambda _cfg: [
            type("Team", (), {"name": "motor", "reward": "zero_reward"})()
        ],
        team_agent_id=lambda name: f"team_{name}",
        reward_topics={"zero_reward": []},
        build_viewer_config=build_viewer_config,
    )


def _viewer_config(_teams: list[Any]) -> dict[str, Any]:
    """A minimal viewer config plotting one topic."""
    return {
        "panels": [
            {
                "name": "Torque",
                "unit": "N·m",
                "series": [
                    {
                        "label": "filtered",
                        "topic": _VIEWER_TOPIC,
                        "kind": "scalar",
                    }
                ],
            }
        ]
    }


def test_trial_wires_the_viewer_as_an_async_agent(
    tmp_path: pathlib.Path, fake_env: type[_FakeEnv]
) -> None:
    """With ``viewer: true`` the trial adds the viewer agent and its launcher.

    The viewer must observe exactly the topics its config plots, and must be
    async on both obs and actions even in a synchronized trial -- a display
    loop that joined a barrier would stall every team it displays.

    Args:
        tmp_path: pytest temporary directory for the trial config.
        fake_env: Recording environment installed by the fixture.
    """
    _run(_trial_cfg(tmp_path, viewer=True), build_viewer_config=_viewer_config)

    process_configs = fake_env.kwargs["process_configs"]
    viewer_process = process_configs[VIEWER_AGENT_ID]
    assert (
        viewer_process["type"] == "agent"
    ), "the viewer runs as an agent process"
    launch_fn_name = viewer_process["launch_fn_name"]
    assert (
        launch_fn_name in fake_env.kwargs["launcher_fns"]
    ), f"'{launch_fn_name}' must be registered as a launcher"

    agents = fake_env.kwargs["agents_config"].agents
    viewer_agent = agents[VIEWER_AGENT_ID]
    assert viewer_agent.obs_spec == [
        {"topic": _VIEWER_TOPIC, "include_age": False}
    ], f"the viewer observes what it plots, got {viewer_agent.obs_spec}"
    assert viewer_agent.async_obs, "the viewer must stay out of the obs barrier"
    assert (
        viewer_agent.async_actions
    ), "the viewer must stay out of the action barrier"
    assert (
        viewer_agent.reward_fn in fake_env.kwargs["reward_fns"]
    ), "the viewer's reward function must be registered"
    assert (
        agents["team_motor"].obs_spec == []
    ), "wiring the viewer must not change the teams' observation specs"


def test_trial_leaves_the_viewer_out_by_default(
    tmp_path: pathlib.Path, fake_env: type[_FakeEnv]
) -> None:
    """Without ``viewer: true`` no viewer process or agent is created.

    Args:
        tmp_path: pytest temporary directory for the trial config.
        fake_env: Recording environment installed by the fixture.
    """
    _run(_trial_cfg(tmp_path, viewer=False), build_viewer_config=_viewer_config)

    assert (
        VIEWER_AGENT_ID not in fake_env.kwargs["process_configs"]
    ), "a sweep must not spawn a viewer unless it was asked for"
    assert (
        VIEWER_AGENT_ID not in fake_env.kwargs["agents_config"].agents
    ), "a sweep must not register a viewer agent unless it was asked for"


def test_trial_rejects_the_viewer_when_the_setup_cannot_build_one(
    tmp_path: pathlib.Path, fake_env: type[_FakeEnv]
) -> None:
    """``viewer: true`` on a setup without a viewer config fails loudly.

    Args:
        tmp_path: pytest temporary directory for the trial config.
        fake_env: Recording environment installed by the fixture.
    """
    with pytest.raises(ValueError, match="viewer"):
        _run(_trial_cfg(tmp_path, viewer=True), build_viewer_config=None)

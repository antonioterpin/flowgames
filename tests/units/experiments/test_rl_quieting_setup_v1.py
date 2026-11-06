"""The rl_quieting setup-v1 run wiring (``rl_quieting/setup_v1``).

``build_run`` turns the shipped Hydra config into the experiment's
processes, env config, reward registry and agents config. These tests pin
what each config choice changes: the reward and the reset baseline score
the flow the agent observes, from the one configured estimator; the
torque node and observation appear only on request; every shipped reward
and region preset composes into a valid reward; and the vision config the
environment spawns passes the vision launcher's own checks.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig

from experiments.rl_quieting.setup_v1.build_config import (
    REWARD_FN_NAME,
    REWARD_REFERENCE_KEY,
)
from experiments.rl_quieting.setup_v1.configs.agents import Agents
from experiments.rl_quieting.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.rl_quieting.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.rl_quieting.setup_v1.run import (
    build_run,
    reward_spec_from_config,
)
from experiments.rl_quieting.shared.flow_rewards import FlowRewardSpec
from experiments.shared import run_storage
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState
from flowgames.environment.types import INJECTED_KEYS_KEY
from flowgames.vision.utils import input_checks as vision_input_checks

_CONFIGS = "experiments.rl_quieting.setup_v1.configs"
_REWARDS = tuple(
    p.name.removesuffix(".yaml")
    for p in files(_CONFIGS).joinpath("reward").iterdir()
    if p.name.endswith(".yaml")
)
_REGIONS = tuple(
    p.name.removesuffix(".yaml")
    for p in files(_CONFIGS).joinpath("region").iterdir()
    if p.name.endswith(".yaml")
)


def _cfg(*overrides: str) -> DictConfig:
    """Compose the shipped config with ``overrides``."""
    with initialize_config_module(config_module=_CONFIGS, version_base=None):
        return compose(config_name="config", overrides=list(overrides))


def _run(*overrides: str) -> dict[str, Any]:
    """``build_run`` on the shipped config with ``overrides``."""
    return build_run(_cfg(*overrides), output_dir="/tmp/rlq", timestamp="t")


def _obs(run: dict[str, Any]) -> list[str]:
    """The agent's observation topics."""
    return list(run["agents_config"].agents[Agents.AGENT_0].obs_topics)


def _reset_collection(run: dict[str, Any]) -> dict[str, Any] | None:
    """The reset's data-collection command data, if any."""
    for stage in run["env_config"]["reset_spec"]:
        for _, cmd in stage:
            if cmd.command == "data_collection":
                return cmd.data
    return None


def test_reward_scores_the_observation_flow() -> None:
    """The reward and its baseline read the flow the agent observes."""
    run = _run("reward.reference=baseline")
    reward = run["reward_fns"][REWARD_FN_NAME]
    assert (
        reward.flow_topic == Topics.VISION_FLOW
    ), "The reward must read the observation flow"
    collection = _reset_collection(run)
    assert collection is not None, "A baseline reward collects at reset"
    assert (
        collection["topic"] == Topics.VISION_FLOW
    ), "The baseline must be collected on the flow the reward reads"


def test_dreamer_run_wires_the_flow_reward() -> None:
    """The selected Dreamer agent is scored by the flow reward."""
    run = _run(
        "agent=dreamer",
        "agent.observations=[flow]",
        "vision.flow_height=16",
        "vision.flow_width=16",
        "reward.quantity=magnitude",
        "reward.reduce=mean",
        "reward.sense=minimize",
        "reward.reference=none",
        "reward.normalize=false",
        "reward.scale=1",
        "region.boxes=[]",
    )
    agent = run["process_configs"][Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_dreamer_agent"
    ), "The selected agent must launch"
    assert (
        run["agents_config"].agents[Agents.AGENT_0].reward_fn == REWARD_FN_NAME
    ), "The agent must be scored by the registered flow reward"
    assert set(run["reward_fns"]) == {
        REWARD_FN_NAME
    }, "The registry holds exactly the flow reward"


def test_flow_only_observation_omits_torque() -> None:
    """Without torque the agent sees flow, motor speeds, previous action."""
    run = _run(
        "agent=dreamer",
        "agent.observations=[flow]",
        "vision.flow_height=16",
        "vision.flow_width=16",
        "reward.quantity=magnitude",
        "reward.reduce=mean",
        "reward.sense=minimize",
        "reward.reference=none",
        "reward.normalize=false",
        "reward.scale=1",
        "region.boxes=[]",
    )
    assert _obs(run) == [
        Topics.VISION_FLOW,
        Topics.MOTOR_SPEED,
        Topics.PREVIOUS_ACTION,
    ], "Unselected torque must not be observed"
    shapes = run["process_configs"][Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]["obs_shapes"]
    assert shapes[Topics.VISION_FLOW] == (
        16,
        16,
        2,
    ), "The flow observation follows the composed vision grid"
    assert (
        Topics.TORQUE_FILTERED not in shapes
    ), "The agent must not declare a torque shape it is not sent"
    assert (
        Nodes.TORQUE not in run["process_configs"]
    ), "Without the torque observation the torque node must not run"


def test_torque_observation_adds_the_torque_node() -> None:
    """Observing ``torque`` runs the sensor and observes its topic."""
    run = _run("agent.observations=[flow,torque]")
    assert (
        Nodes.TORQUE in run["process_configs"]
    ), "The torque observation needs the torque node"
    assert Topics.TORQUE_FILTERED in _obs(
        run
    ), "The agent must observe the filtered torque"
    assert (
        Nodes.TORQUE in run["env_config"]["command_topics"]
    ), "The running torque node takes lifecycle commands"


def test_observations_select_exactly_the_optional_topics() -> None:
    """The observation list alone decides the optional observations."""
    run = _run("agent.observations=[torque]")
    assert _obs(run) == [
        Topics.TORQUE_FILTERED,
        Topics.MOTOR_SPEED,
        Topics.PREVIOUS_ACTION,
    ], "Torque without flow must drop the flow observation"
    assert (
        Nodes.VISION in run["process_configs"]
    ), "The camera still runs: the reward scores its flow"


def test_unknown_observation_is_rejected() -> None:
    """A misspelt observation fails at build time."""
    with pytest.raises(ValueError, match=r"agent\.observations"):
        _run("agent.observations=[flw]")


def test_estimator_feeds_observation_and_reward() -> None:
    """``agent.estimator`` picks the one estimator both flows come from."""
    run = _run("agent.estimator=admm_huber_dis")
    vision = run["process_configs"][Nodes.VISION]["config"]
    assert (
        vision["ff_estimator_config"]["estimator"] == "consensus"
    ), "The named estimator resolves through the shared variants"


def test_magnitude_reward_scores_without_a_baseline() -> None:
    """``reward=quieting`` scores -(mean |u|), with no reset baseline."""
    run = _run(
        "agent=dreamer",
        "agent.observations=[flow]",
        "vision.flow_height=16",
        "vision.flow_width=16",
        "reward.quantity=magnitude",
        "reward.reduce=mean",
        "reward.sense=minimize",
        "reward.reference=none",
        "reward.normalize=false",
        "reward.scale=1",
        "region.boxes=[]",
    )
    assert (
        _reset_collection(run) is None
    ), "A reference-free reward needs no baseline"
    flow = np.zeros((16, 16, 2), dtype=np.float32)
    flow[..., 0], flow[..., 1] = 3.0, 4.0
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()},
        latest_measurements={Topics.VISION_FLOW: flow},
    )
    assert run["reward_fns"][REWARD_FN_NAME](state) == pytest.approx(
        -5.0
    ), "Minimizing magnitude negates the mean flow magnitude"


@pytest.mark.parametrize("reward", _REWARDS)
@pytest.mark.parametrize("region", _REGIONS)
def test_every_shipped_preset_composes(reward: str, region: str) -> None:
    """Every reward x region preset is a valid reward spec."""
    spec = reward_spec_from_config(_cfg(f"reward={reward}", f"region={region}"))
    assert isinstance(spec, FlowRewardSpec), "Each preset must validate"


def test_region_override_reaches_the_reward() -> None:
    """A CLI region lands on the reward's mask."""
    spec = reward_spec_from_config(_cfg("region.boxes=[[0.0,0.0,0.5,0.5]]"))
    assert spec.region.boxes == (
        (0.0, 0.0, 0.5, 0.5),
    ), "The overridden box must reach the reward"


def test_cylinder_count_sets_the_action_width() -> None:
    """The agent commands exactly the configured cylinders."""
    run = _run("cylinders=three")
    actions = run["process_configs"][Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]["action_descriptions"][Topics.MOTOR_ACTION]
    assert actions["size"] == 3, "Three cylinders mean a width-3 action"


@pytest.mark.parametrize(
    ("overrides", "sine"),
    [
        (("agent=oracle",), {"amp": 1.0, "bias": 0.0, "freq_hz": 3.0}),
        (("agent=static",), {"amp": 0.0, "bias": 0.0, "freq_hz": 3.0}),
        (
            ("agent=static", "agent.sine.bias=0.3"),
            {"amp": 0.0, "bias": 0.3, "freq_hz": 3.0},
        ),
    ],
    ids=["sine", "no_motion", "constant_offset"],
)
def test_baselines_run_the_scripted_oracle(
    overrides: tuple[str, ...], sine: dict[str, float]
) -> None:
    """The baseline presets run the oracle with their sine, same reward."""
    run = _run(*overrides)
    agent = run["process_configs"][Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_oracle_agent"
    ), "A baseline preset must launch the scripted oracle"
    assert (
        agent["launch_fn_name"] in run["launcher_fns"]
    ), "The oracle launcher must be registered for the run"
    assert (
        agent["config"]["sine"] == sine
    ), "The preset's sine must reach the oracle"
    assert (
        run["agents_config"].agents[Agents.AGENT_0].reward_fn == REWARD_FN_NAME
    ), "A baseline is scored by the same flow reward as Dreamer"


def test_baseline_rejects_a_sine_out_of_the_action_range() -> None:
    """``|amp| + |bias| > 1`` would command past full speed."""
    with pytest.raises(ValueError, match=r"agent\.sine"):
        _run("agent=oracle", "agent.sine.bias=0.5")


def test_unsupported_agent_is_rejected() -> None:
    """Only the agents rl_quieting wires are accepted."""
    with pytest.raises(ValueError, match="rl_quieting runs"):
        build_process_configs(
            agent_type="ppo",
            layout=None,  # type: ignore[arg-type]
            observations=frozenset({Topics.VISION_FLOW}),
            estimator="dis_jax",
            vision_overrides=None,
            max_episodes=1,
            max_steps_per_episode=1,
            logdir="/tmp/l",
        )


@pytest.mark.parametrize(
    "overrides",
    [(), ("agent.observations=[torque]",)],
    ids=["flow_observed", "flow_not_observed"],
)
def test_spawned_vision_config_passes_the_launcher_checks(
    overrides: tuple[str, ...],
) -> None:
    """The vision node's own validation accepts the shipped wiring."""
    config = dict(_run(*overrides)["process_configs"][Nodes.VISION]["config"])
    injected = {
        "env_node_name": Nodes.ENV,
        "command_topic": Topics.VISION_CMD,
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "run_start_time": 0.0,
        "name": Nodes.VISION,
    }
    config.update(injected)
    config[INJECTED_KEYS_KEY] = sorted(injected)
    vision_input_checks(config, NETWORK_CONFIG)


def test_reset_baseline_feeds_the_reward() -> None:
    """The reset's collection writes the reference the reward scores by."""
    run = _run(
        "reward.reference=baseline",
        "reward.normalize=true",
        "baseline.skip_samples=0",
        "baseline.n_samples=2",
    )
    collect = _reset_collection(run)
    assert collect is not None, "A baseline reward collects at reset"
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    baseline = np.zeros((16, 16, 2), dtype=np.float32)
    baseline[..., 0] = 2.0
    for _ in range(2):
        state, _ = collect["fn"](state, baseline)
    assert state.extra[REWARD_REFERENCE_KEY] == pytest.approx(
        2.0
    ), "The baseline is the mean speed over the collected fields"

    quieter = baseline / 2.0
    state = state.update(latest_measurements={Topics.VISION_FLOW: quieter})
    reward = run["reward_fns"][REWARD_FN_NAME](state)
    assert reward == pytest.approx(
        0.5
    ), "Half the baseline speed scores +0.5 with the normalized preset"


def test_storage_captures_images_and_flow_periodically() -> None:
    """Storage arms the vision node's periodic full-payload capture."""
    run = _run("storage.image_period_s=3.0", "storage.flow_period_s=0.25")
    vision = run["process_configs"][Nodes.VISION]["config"]
    assert vision["log_full_s"] == {
        "image": 3.0,
        "flow": 0.25,
    }, "The capture periods must reach the vision node"


def test_storage_off_captures_nothing() -> None:
    """Without storage the vision node captures no payload."""
    vision = _run("storage.enabled=false")["process_configs"][Nodes.VISION][
        "config"
    ]
    assert not any(
        (vision.get("log_full_s") or {}).values()
    ), "Storage off must not capture images or flow"


def test_storage_attaches_to_the_run_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run folder's handler stores every FlowGames event."""
    attached: list[tuple[Any, list[str]]] = []
    monkeypatch.setattr(
        run_storage.gg,
        "attach",
        lambda handler, scopes: attached.append((handler, scopes)),
    )
    run_storage.attach_run_storage("/tmp/rlq-run", experiment="rl_quieting")
    [(handler, scopes)] = attached
    assert isinstance(
        handler, run_storage.gg.LocalStorageHandler
    ), "The run must store its events locally"
    assert scopes == [
        "flowgames",
        "flowgames_payloads",
    ], "Every FlowGames event, payloads kept off W&B included, must be stored"
    assert (
        "/tmp/rlq-run" in handler.name
    ), "Each run folder needs its own handler name"


def test_viewer_off_adds_nothing() -> None:
    """The default run has no viewer and publishes no image pair."""
    run = _run(
        "agent=dreamer",
        "agent.observations=[flow]",
        "vision.flow_height=16",
        "vision.flow_width=16",
        "reward.quantity=magnitude",
        "reward.reduce=mean",
        "reward.sense=minimize",
        "reward.reference=none",
        "reward.normalize=false",
        "reward.scale=1",
        "region.boxes=[]",
    )
    assert "viewer" not in run["process_configs"], "No viewer by default"
    vision = run["process_configs"][Nodes.VISION]["config"]
    assert not vision["publish"]["image"], "No viewer, no published pair"


def test_viewer_shows_the_pair_the_flow_and_every_motor() -> None:
    """viewer=true serves the camera pair, the flow and one panel a motor."""
    run = _run("viewer=true", "cylinders=three", "viewer_image_shape=[100,120]")
    process = run["process_configs"]["viewer"]
    assert (
        process["launch_fn_name"] in run["launcher_fns"]
    ), "The viewer's launcher must be registered for the run"
    config = process["config"]["viewer_config"]
    assert {s["topic"] for s in config["streams"]} == {
        Topics.VISION_IMAGES,
        Topics.VISION_FLOW,
    }, "The viewer must stream the camera pair and the flow"
    names = [panel["name"] for panel in config["panels"]]
    assert (
        sum(n.startswith("cylinder") for n in names) == 3
    ), "Every cylinder gets a panel"
    assert (
        sum(n.startswith("propeller") for n in names) == 2
    ), "Every propeller gets a panel"
    vision = run["process_configs"][Nodes.VISION]["config"]
    assert vision["publish"]["image"], "The viewer needs the pair published"
    assert vision["image_display_shape"] == [
        100,
        120,
    ], "The published pair must be downscaled for the bus"
    viewer_obs = run["agents_config"].agents["viewer"].obs_topics
    assert Topics.VISION_IMAGES in viewer_obs, "The viewer pulls the pair"


def test_viewer_shows_the_torque_only_when_observed() -> None:
    """The torque panel follows the torque node, which runs when observed."""
    without = _run("viewer=true")["process_configs"]["viewer"]["config"]
    with_torque = _run("viewer=true", "agent.observations=[flow,torque]")[
        "process_configs"
    ]["viewer"]["config"]
    assert "Torque" not in [
        p["name"] for p in without["viewer_config"]["panels"]
    ], "No torque node, no torque panel"
    assert "Torque" in [
        p["name"] for p in with_torque["viewer_config"]["panels"]
    ], "An observed torque gets a panel"


def test_environment_relays_the_image_pair() -> None:
    """The env subscribes to the pair, so the viewer can show it."""
    subs = NETWORK_CONFIG.get_subscribers_for_node(Nodes.ENV)
    assert (
        Topics.VISION_IMAGES in subs
    ), "The env must hold the pair the viewer pulls"


@pytest.mark.parametrize(
    ("storage", "expected"),
    [
        ({"enabled": False, "image_period_s": 0.5}, {}),
        (
            {"enabled": True, "image_period_s": 0.1, "flow_period_s": None},
            {
                "log_full_s": {"image": 0.1, "flow": None},
                "log_full_wandb": True,
            },
        ),
        (
            {
                "enabled": True,
                "image_period_s": 0.1,
                "flow_period_s": 0.1,
                "wandb_payloads": False,
            },
            {
                "log_full_s": {"image": 0.1, "flow": 0.1},
                "log_full_wandb": False,
            },
        ),
    ],
)
def test_storage_sets_the_vision_capture(
    storage: dict[str, Any], expected: dict[str, Any]
) -> None:
    """Storage arms the capture periods and the payloads' W&B routing."""
    assert (
        run_storage.storage_vision_overrides(storage) == expected
    ), f"Unexpected vision overrides for {storage}"


def test_rl_quieting_keeps_its_payloads_in_wandb() -> None:
    """rl_quieting's default storage still sends its pairs to W&B."""
    vision = _run()["process_configs"][Nodes.VISION]["config"]
    assert (
        vision["log_full_wandb"] is True
    ), "rl_quieting's captured pairs must keep reaching W&B"

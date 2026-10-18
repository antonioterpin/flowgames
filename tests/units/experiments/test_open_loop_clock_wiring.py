"""Clock wiring for open-loop trials (issue #146).

Setup v1 paces every team through the environment clock: the env config
carries the clock block, each sine agent samples at the clock topic, and
every team's obs spec requires the topic so a step needs a fresh tick.
Without this wiring the agents have no observation requirements and step
at RPC speed, exhausting the episode budget in seconds.
"""

from __future__ import annotations

import pytest

from experiments.open_loop_optimization.common.run_one import (
    AgentServerConstants,
    _build_agents_config,
    _resolve_clock,
)
from experiments.open_loop_optimization.setup_v1 import base_configs
from experiments.open_loop_optimization.setup_v1.base_configs import (
    CLOCK_TICK_HZ,
    build_base_configs,
    team_agent_id,
    teams_from_config,
)
from experiments.open_loop_optimization.setup_v1.configs.network import (
    Nodes,
    Topics,
)

_TEAMS_CFG = {
    "cyl": {
        "reward": "drag_reduction",
        "sine": {"amp": 1.0, "bias": 0.0, "freq_hz": 3.0, "max_rpm": 150.0},
        "motors": [{"id": 1}],
    },
    "props": {
        "reward": "zero_reward",
        "sine": {"amp": 0.0, "bias": 1.0, "freq_hz": 0.0, "max_rpm": 800.0},
        "motors": [{"id": 19}, {"id": 20}],
    },
}

_AGENT_SERVER = AgentServerConstants(
    env_agent_rpc_port=2500,
    env_agent_server_name="test",
    sync_actions=False,
    sync_obs=False,
)


def _v1_configs() -> tuple[dict, dict]:
    """(process_configs, env_config) for the standard two-team setup."""
    teams = teams_from_config(_TEAMS_CFG)
    process_configs, env_config, _, _ = build_base_configs(teams)
    return process_configs, env_config


class TestSetupV1ClockWiring:
    """build_base_configs produces a consistent clock configuration."""

    def test_env_config_carries_clock_block(self) -> None:
        """The env config carries the setup's clock block."""
        _, env_config = _v1_configs()
        assert env_config["clock"] == {
            "topic": Topics.CLOCK,
            "tick_hz": CLOCK_TICK_HZ,
        }, "the env config carries the real-time 30 Hz clock block"

    def test_every_team_agent_samples_the_clock_topic(self) -> None:
        """Every sine agent is stamped with the env clock topic."""
        process_configs, env_config = _v1_configs()
        agent_cfgs = [
            cfg["config"]
            for cfg in process_configs.values()
            if cfg["type"] == "agent"
        ]
        assert len(agent_cfgs) == len(_TEAMS_CFG), "one sine agent per team"
        for cfg in agent_cfgs:
            assert (
                cfg["clock_topic"] == env_config["clock"]["topic"]
            ), "every sine agent samples the env clock topic"


class TestBuildAgentsConfig:
    """Every team requires the clock topic in its obs spec."""

    def test_obs_specs_require_the_clock_topic(self) -> None:
        """With a clock, every team's obs spec requires the topic."""
        teams = teams_from_config(_TEAMS_CFG)
        agents_config = _build_agents_config(
            teams=teams,
            reward_fn_keys={
                team_agent_id(name): "zero_reward" for name in _TEAMS_CFG
            },
            agent_server=_AGENT_SERVER,
            team_agent_id=team_agent_id,
            clock_topic=Topics.CLOCK,
        )
        assert set(agents_config.agents) == {
            team_agent_id(name) for name in _TEAMS_CFG
        }, "one configured agent per team"
        for agent_cfg in agents_config.agents.values():
            assert agent_cfg.obs_spec == [
                Topics.CLOCK
            ], "every team's step requires a fresh clock tick"

    def test_no_clock_leaves_obs_specs_empty(self) -> None:
        """Without a clock, obs specs stay empty as before."""
        teams = teams_from_config(_TEAMS_CFG)
        agents_config = _build_agents_config(
            teams=teams,
            reward_fn_keys={
                team_agent_id(name): "zero_reward" for name in _TEAMS_CFG
            },
            agent_server=_AGENT_SERVER,
            team_agent_id=team_agent_id,
            clock_topic=None,
        )
        for agent_cfg in agents_config.agents.values():
            assert (
                agent_cfg.obs_spec == []
            ), "setups without a clock keep empty obs specs"


class TestResolveClock:
    """Trial-level clock overrides."""

    def test_overrides_the_tick_rate(self) -> None:
        """A trial override updates the rate in the env config."""
        _, env_config = _v1_configs()
        topic = _resolve_clock(env_config, {"clock": {"tick_hz": 60.0}})
        assert topic == Topics.CLOCK, "the topic stays the setup's"
        assert env_config["clock"] == {
            "topic": Topics.CLOCK,
            "tick_hz": 60.0,
        }, "a trial override replaces the rate in place"

    def test_rejects_topic_override(self) -> None:
        """A per-trial topic override is rejected."""
        _, env_config = _v1_configs()
        with pytest.raises(ValueError, match="topic cannot be overridden"):
            _resolve_clock(env_config, {"clock": {"topic": "other"}})

    def test_no_clock_setup_stays_unpaced(self) -> None:
        """Setups without a clock ignore trial clock overrides."""
        env_config: dict = {"env_node_name": "environment"}
        topic = _resolve_clock(env_config, {"clock": {"tick_hz": 60.0}})
        assert topic is None, "no clock topic without a clock block"
        assert (
            "clock" not in env_config
        ), "trial clock overrides never create a clock"


@pytest.mark.parametrize("hardware", [True, False])
def test_position_reset_sequence(monkeypatch, hardware):
    """Reset all configured motors before baseline, settling and calibration."""
    monkeypatch.setattr(base_configs, "RUN_ON_HARDWARE", hardware)
    teams = base_configs.teams_from_config(
        {
            "cyl": {
                "reward": "drag_reduction",
                "sine": {"amp": 1, "bias": 0, "freq_hz": 1, "max_rpm": 150},
                "motors": [{"id": 2}],
            },
            "props": {
                "reward": "zero_reward",
                "sine": {"amp": 0, "bias": 0.9, "freq_hz": 0, "max_rpm": 800},
                "motors": [{"id": 19}, {"id": 20}],
            },
        }
    )
    _processes, env, _, _ = base_configs.build_base_configs(teams)
    steps = env["reset_spec"]
    commands = [step[0][1] for step in steps]
    zeros = {"2": 0.0, "19": 0.0, "20": 0.0}
    if hardware:
        assert commands[1].data == {
            "actuation_mode": "position",
            "values": {motor_id: -1.0 for motor_id in zeros},
            "wait": True,
        }, (
            "Hardware reset must align all configured motors to encoder zero and wait."
        )
        assert steps[1][0][0] == Nodes.MOTORS, (
            "The position reset must target the motor node."
        )
        baseline = commands[2]
    else:
        assert all(
            cmd.data.get("actuation_mode") != "position" for cmd in commands
        ), (
            "Simulation reset must not issue hardware position commands."
        )
        assert steps[0][0][0] == Nodes.TORQUE, (
            "Simulation reset must clear the torque simulation first."
        )
        commands = commands[1:]
        baseline = commands[1]
    assert commands[0].data == {
        "actuation_mode": "speed",
        "values": zeros,
        "wait": False,
    }, (
        "Reset must stop all configured motors before applying the baseline."
    )
    assert baseline.data == {
        "actuation_mode": "speed",
        "values": {"2": 0.0, "19": 0.9, "20": 0.9},
        "wait": False,
    }, (
        "Reset must restore the configured cylinder and propeller speed baselines."
    )

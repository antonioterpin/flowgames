r"""Launcher for sinusoidal control agents in FlowGames experiments."""

from __future__ import annotations

import math
import time
from typing import Any

import portal
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesAction
from flowgames.utils import POLLING_TIME_S, flag_to_bool


def launch_sine_agent(  # noqa: PLR0912, PLR0915
    config: dict[str, Any],
    agents_config: AgentsConfig,
    _: TinyNetworkConfig,
) -> int:
    r"""Launch a sinusoidal agent.

    Generates sinusoidal commands, one per actuator:

    .. math::

        u_i(t) = \text{bias}_i + \text{amp}_i \cdot
                 \sin(2\pi \cdot \text{freq\_hz}_i \cdot t)

    Parameters can be scalars (broadcast to all actuators) or lists
    (per-actuator).

    Args:
        config: Agent config dictionary.
        agents_config: AgentsConfig instance.
        _: TinyNetworkConfig (unused).

    Returns:
        Exit code (0 = clean exit, non-zero = error).

    Raises:
        ValueError: If parameters are invalid or mismatched.
    """
    agent_id = str(config["agent_id"])
    action_topic = str(config["action_topic"])
    n_actuators = int(config.get("n_actuators", 1))

    motor_ids_param = config.get("motor_ids")
    if motor_ids_param is not None:
        motor_ids = [int(m) for m in motor_ids_param]
        if len(motor_ids) != n_actuators:
            raise ValueError(
                f"Parameter 'motor_ids' length ({len(motor_ids)}) "
                f"does not match n_actuators ({n_actuators})"
            )
    else:
        motor_ids = list(range(n_actuators))

    # Normalize parameters to lists (scalars broadcast, lists must match
    # n_actuators)
    amps = _as_list(config.get("amp", 0.5), n_actuators, "amp")
    freqs = _as_list(config.get("freq_hz", 1.0), n_actuators, "freq_hz")
    biases = _as_list(config.get("bias", 0.0), n_actuators, "bias")

    # Validate normalization constraint for each actuator
    for i, (bias, amp) in enumerate(zip(biases, amps)):
        if bias + abs(amp) > 1.0 or bias - abs(amp) < -1.0:
            raise ValueError(
                f"Actuator {i}: invalid amplitude/bias: bias={bias}, "
                f"amp={amp}. Constraint: abs(bias) + abs(amp) <= 1.0"
            )

    # Optional command rate limit (Hz). 0 = unlimited (send as fast as the RPC
    # allows). Set e.g. rate_hz=30 for a steady 30 Hz control loop.
    rate_hz = float(config.get("rate_hz", 0.0))
    period = 1.0 / rate_hz if rate_hz > 0.0 else 0.0

    client = portal.Client(
        f"127.0.0.1:{agents_config.env_agent_rpc_port}",
        name=f"sine-agent-{agent_id}",
        logging=False,
        maxinflight=1,  # Ensure the agent sends only one request at a time.
    )

    # Anchor the sine phase to the first ready observation of each episode.
    # The reset / torque-reference window before an episode starts is
    # jitter-dependent, so this keeps every episode reproducible from phase 0.
    t_start: float | None = None
    episode_terminated = True  # The first ready observation starts episode 0.
    next_tick: float | None = None

    while True:
        # Inner polling loop: wait until ready
        while True:
            feedback = client.get_obs(agent_id).result()
            if feedback is None:
                raise RuntimeError(f"Agent '{agent_id}' received None feedback")

            run_done = flag_to_bool(feedback.get("run_done", False))
            if run_done:
                return 0

            if flag_to_bool(feedback.get("episode_done", False)):
                episode_terminated = True

            ready = flag_to_bool(feedback.get("ready", False))
            if ready:
                break

            time.sleep(POLLING_TIME_S)

        # Consume the episode boundary exactly once, on its first ready obs.
        if episode_terminated or t_start is None:
            t_start = time.perf_counter()
            next_tick = None  # Reset the rate schedule across episodes.
            episode_terminated = False

        # Rate limit: pace commands to ``rate_hz`` on a steady tick schedule,
        # then sample the sine at the (post-wait) tick time.
        if period > 0.0:
            now = time.perf_counter()
            if next_tick is None:
                next_tick = now
            elif now < next_tick:
                time.sleep(next_tick - now)
            next_tick = max(next_tick + period, time.perf_counter())

        # Compute elapsed time and generate sinusoidal commands
        t = time.perf_counter() - t_start

        # Compute command for each actuator
        commands = []
        for bias, amp, freq_hz in zip(biases, amps, freqs):
            if freq_hz == 0.0:
                u = bias + amp
            else:
                u = bias + amp * math.sin(2.0 * math.pi * freq_hz * t)
            commands.append(float(u))

        action_value = {str(motor_ids[i]): v for i, v in enumerate(commands)}

        action = FlowGamesAction(
            agent_id=agent_id, actions={action_topic: action_value}
        )

        client.perform_action(action.to_dict()).result()


def _as_list(param: Any, n: int, name: str) -> list[float]:
    """Broadcast a scalar to ``n`` values, or validate a list of len ``n``."""
    if isinstance(param, (list, tuple)):
        values = [float(x) for x in param]
        if len(values) != n:
            raise ValueError(
                f"Parameter '{name}' list length ({len(values)}) "
                f"does not match n_actuators ({n})"
            )
        return values
    return [float(param)] * n

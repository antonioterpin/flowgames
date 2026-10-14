"""PPO learns the resonant benchmark's known optimum: drive the motor at 1 Hz.

The RL counterpart of test_open_loop_optimizer. Both target the same benchmark
(``resonant_drag_law``, torque = the command's Fourier amplitude at 1 Hz) and
the same known optimum (oscillate at the resonant frequency at maximum
amplitude). The open-loop test searches sine parameters with a GridSolver; here
a PPO agent *learns* a closed-loop policy that produces it.

A lightweight in-process Gymnasium env exposes a phase clock as observation (a
Markov policy can only produce a periodic command if it observes phase) and a
dense per-step reward ``2*u*sin(2*pi*f0*t)`` -- the instantaneous integrand of
the law's matched filter, whose optimum coincides with the law's (a 1 Hz,
maximum-amplitude command). The test trains PPO, then verifies the *learned*
policy against the real ``resonant_drag_law``: its command's dominant frequency
is 1 Hz and its windowed torque is near the optimum, far above zero-, wrong-
frequency-, and random-action baselines.

Requires the optional ``stable-baselines3`` extra (stable-baselines3 + torch),
which is *not* installed by CI's ``uv sync --extra dev``. Install it with
``uv sync --extra dev --extra stable-baselines3``; the module-level
``importorskip`` guards below skip the whole module when it is absent. The
module carries the ``rl`` marker so these tests can be selected (or excluded)
with ``-m rl``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.rl

pytest.importorskip("torch", reason="Requires the stable-baselines3 extra")
pytest.importorskip(
    "stable_baselines3", reason="Requires the stable-baselines3 extra"
)

import gymnasium as gym
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from flowgames.sim_water_channel.laws import resonant_drag_law

_HZ = 30.0
_F0 = 1.0
_WINDOW_S = 2.0
# _EP_LEN/_HZ must be an integer number of 1/_F0 periods so the rollout's
# per-episode reset stays phase-continuous for the continuous-time law eval.
_EP_LEN = int(_WINDOW_S * _HZ) * 2
_ROLLOUT = _EP_LEN * 2
_SEED = 0
_TIMESTEPS = 8000


class ResonantBenchmarkEnv(gym.Env):
    """Gymnasium env whose optimum is a 1 Hz max-amplitude motor command.

    Observation is the resonant phase clock ``[sin(phase), cos(phase)]`` with
    ``phase = 2*pi*f0*t/hz``; action is a scalar motor command in [-1, 1]. The
    dense reward ``2*u*sin(phase)`` shares its optimum with
    ``resonant_drag_law`` (verified against the law itself in the test).
    """

    # Mirrors ``gymnasium.Env.metadata``, which upstream declares as a plain
    # (non-ClassVar) annotation; a ClassVar override is an incompatible one.
    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012

    def __init__(self) -> None:
        """Initialize the observation/action spaces and the step counter."""
        self.observation_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self._t = 0

    def _phase(self) -> float:
        """Return the resonant phase ``2*pi*f0*t/hz`` at the current step.

        Returns:
            The phase angle in radians for the current step counter.
        """
        return 2.0 * np.pi * _F0 * self._t / _HZ

    def _obs(self) -> np.ndarray:
        """Return the phase-clock observation ``[sin(phase), cos(phase)]``.

        Returns:
            A float32 array holding the sine and cosine of the current phase.
        """
        ph = self._phase()
        return np.array([np.sin(ph), np.cos(ph)], dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset the phase clock to zero and return the initial observation.

        Args:
            seed: Optional RNG seed forwarded to the base ``gym.Env``.
            options: Optional reset options (unused; present for the gym API).

        Returns:
            A tuple of the initial phase-clock observation and an empty info
            dict.
        """
        super().reset(seed=seed)
        self._t = 0
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple:
        """Apply a motor command, advance the clock, and score the step.

        Args:
            action: The motor command; its first element is clipped to
                [-1, 1].

        Returns:
            A 5-tuple ``(obs, reward, terminated, truncated, info)`` where
            reward is ``2*u*sin(phase)`` and ``truncated`` flags the episode
            length.
        """
        u = float(np.clip(np.ravel(action)[0], -1.0, 1.0))
        reward = 2.0 * u * float(np.sin(self._phase()))
        self._t += 1
        return self._obs(), reward, False, self._t >= _EP_LEN, {}


def _rollout(
    model: PPO | None, env: ResonantBenchmarkEnv
) -> tuple[np.ndarray, float]:
    """Run a deterministic (or seeded-random, if ``model`` is None) rollout.

    Args:
        model: The trained PPO policy queried deterministically, or None to
            sample seeded-random actions instead.
        env: The benchmark env stepped over the rollout, reset on episode end.

    Returns:
        The command sequence and the mean per-step reward.
    """
    env.action_space.seed(_SEED)
    obs, _ = env.reset(seed=_SEED)
    commands: list[float] = []
    rewards: list[float] = []
    for _ in range(_ROLLOUT):
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)
        commands.append(float(np.clip(np.ravel(action)[0], -1.0, 1.0)))
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            obs, _ = env.reset(seed=_SEED)
    return np.asarray(commands), float(np.mean(rewards))


def _law_torque(commands: np.ndarray, resonant_freq_hz: float = _F0) -> float:
    """Steady-state torque resonant_drag_law yields for a command at f0.

    Args:
        commands: The motor-command sequence fed step-by-step into the law.
        resonant_freq_hz: The resonance the law is matched to (defaults to f0).

    Returns:
        The last non-None windowed torque the law emits for the command.
    """
    params = {
        "actuator_key": "motor",
        "resonant_freq_hz": resonant_freq_hz,
        "update_hz": _HZ,
        "window_s": _WINDOW_S,
    }
    state: dict = {}
    last = 0.0
    for u in commands:
        sensors, state = resonant_drag_law(
            params, {"motor": [float(u)]}, {}, state
        )
        if sensors["torque"] is not None:
            last = float(sensors["torque"])
    return last


def _dominant_freq_hz(commands: np.ndarray) -> float:
    """Frequency of the largest rFFT component of the (DC-removed) command.

    Args:
        commands: The command sequence whose dominant frequency is measured.

    Returns:
        The frequency in Hz of the largest-magnitude rFFT bin.
    """
    centered = commands - commands.mean()
    spectrum = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / _HZ)
    return float(freqs[int(np.argmax(spectrum))])


def test_ppo_learns_to_drive_at_the_resonant_frequency() -> None:
    """A trained PPO policy drives the motor at 1 Hz, maximizing law torque."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(_SEED)
    set_random_seed(_SEED, using_cuda=False)
    model = PPO(
        "MlpPolicy",
        ResonantBenchmarkEnv(),
        seed=_SEED,
        n_steps=512,
        batch_size=128,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=_TIMESTEPS)

    learned, learned_reward = _rollout(model, ResonantBenchmarkEnv())
    _, random_reward = _rollout(None, ResonantBenchmarkEnv())

    learned_torque = _law_torque(learned)
    off_resonant_torque = _law_torque(learned, resonant_freq_hz=2.0)
    # Learning happened: the trained policy far outscores random actions
    # (a random command is uncorrelated with the phase clock -> mean reward ~0).
    assert (
        learned_reward > random_reward + 0.5
    ), "The trained policy must far outscore random actions."
    assert (
        random_reward < 0.3
    ), "A random command must stay uncorrelated with the phase clock."
    # The learned command oscillates at the resonant frequency (exact bin)...
    assert _dominant_freq_hz(learned) == pytest.approx(
        _F0, abs=0.06
    ), "The learned command must oscillate at the resonant frequency."
    # ...at near-maximum amplitude (the 1 Hz bang-bang ceiling is ~1.276, just
    # above 4/pi); the upper bound guards against a reward-scale bug.
    assert 0.8 < learned_torque < 1.30, (
        "The learned torque must be near the bang-bang ceiling but below "
        "the reward-scale-bug bound."
    )
    assert (
        np.sqrt(np.mean(learned**2)) > 0.5
    ), "The learned command must drive at substantial amplitude."
    # ...and is *specifically* 1 Hz: the same learned command scores ~0 through
    # the real law matched to a different (2 Hz) resonance.
    assert (
        off_resonant_torque < 0.2
    ), "The learned command must score ~0 against a 2 Hz resonance."

"""Real-time latency check for the flow estimator.

PIV control needs the flow estimate well under the camera period, so the
estimator must run in < 3 ms per frame. This is a GPU target (an RTX 5090 in
practice); on a CPU-only jax install it is skipped, since the CPU fallback is
~40x too slow and not representative. Run with the GPU jaxlib, e.g.:

    uv run --extra cuda13 \
        pytest tests/units/vision/test_flow_estimator_latency.py
"""

from __future__ import annotations

import time

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.sim_diagnostics.vision_flow import (
    DEFAULT_CONFIG,
    build_flow_estimator,
    flow_shape_from_config,
)

LATENCY_THRESHOLDS_S = [0.003]


def _has_gpu() -> bool:
    """Return True if jax exposes a GPU device."""
    return any(device.platform == "gpu" for device in jax.devices())


@pytest.mark.skipif(
    not _has_gpu(),
    reason="flow latency is a GPU target; no GPU jaxlib present "
    "(use the cuda13 extra)",
)
@pytest.mark.parametrize("threshold_s", LATENCY_THRESHOLDS_S)
def test_flow_estimator_latency_under_threshold(threshold_s: float) -> None:
    """The jitted flow estimate must run under the latency threshold (GPU)."""
    cfg = gg.load_configuration(DEFAULT_CONFIG)
    image_shape = tuple(cfg["camera"]["image_shape"])
    estimator_config = cfg["ff_estimator_config"]
    flow_shape = flow_shape_from_config(image_shape, estimator_config)

    step_fn, make_state = build_flow_estimator(
        image_shape, flow_shape, estimator_config
    )
    rng = np.random.default_rng(0)
    i1 = jnp.asarray(rng.random((1, *image_shape)), dtype=jnp.float32)
    i2 = jnp.asarray(rng.random((1, *image_shape)), dtype=jnp.float32)
    state = make_state(i1)

    # Warm up / compile.
    step_fn(i1, i2, state).block_until_ready()

    times = []
    for _ in range(20):
        start = time.perf_counter()
        step_fn(i1, i2, state).block_until_ready()
        times.append(time.perf_counter() - start)
    median_s = sorted(times)[len(times) // 2]

    assert median_s < threshold_s, (
        f"flow estimation took {median_s * 1000:.2f} ms/frame "
        f"(threshold {threshold_s * 1000:.0f} ms)"
    )

"""Building the flowgym flow estimator from a config block.

Shared by the sim-mode PIV diagnostic (which reconstructs a known flow)
and the latency benchmark (which times a step): both need the estimator
built at exactly the shapes the config implies, and the output grid is
not stated directly -- it follows from the resize steps.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flowgym.make import make_estimator


def flow_shape_from_config(
    image_shape: tuple[int, int], estimator_config: dict
) -> tuple[int, int]:
    """Derive the estimator's output flow (H, W) from its config.

    Mirrors the publisher: the final grid is set by a ``resize_flow``
    postprocess if present (it has precedence), else a ``resize_image``
    preprocess, else the full image resolution.

    Args:
        image_shape: Input image (H, W).
        estimator_config: The estimator config block.

    Returns:
        The output flow shape (H, W).
    """
    cfg = estimator_config.get("config", {})
    for step in cfg.get("postprocess", []):
        if step.get("name") == "resize_flow":
            return int(step["target_height"]), int(step["target_width"])
    for step in cfg.get("preprocess", []):
        if step.get("name") == "resize_image":
            return int(step["target_height"]), int(step["target_width"])
    return image_shape


def build_flow_estimator(
    image_shape: tuple[int, int],
    flow_shape: tuple[int, int],
    estimator_config: dict,
    *,
    seed: int = 0,
):
    """Build the flowgym flow estimator at the configured shapes.

    Args:
        image_shape: Input image (H, W).
        flow_shape: Output flow (H, W).
        estimator_config: The flowgym estimator config.
        seed: PRNG seed for state initialization.

    Returns:
        ``(step_fn, make_state)`` where ``make_state(img1)`` creates the
        estimator state and ``step_fn(img1, img2, state)`` returns the flow of
        shape (flow_H, flow_W, 2). Both images are jax arrays (1, H, W).
    """
    h, w = image_shape
    fh, fw = flow_shape
    trained_state, create_state_fn, compute_estimate_fn, model = make_estimator(
        estimator_config,
        image_shape=(1, h, w),
        estimate_shape=(1, fh, fw, 2),
    )
    if create_state_fn is None:
        raise RuntimeError("flowgym failed to build the estimator.")
    key = jax.random.PRNGKey(seed)
    jit = bool(estimator_config.get("config", {}).get("jit", True))

    def make_state(img1: jnp.ndarray) -> dict:
        return create_state_fn(img1, key)

    def _step(img1: jnp.ndarray, img2: jnp.ndarray, state: dict):
        for preprocess in model.preprocessing_steps:
            img1 = preprocess(img1)
        state = {**state, "images": state["images"].at[:, -1, ...].set(img1)}
        next_state, _ = compute_estimate_fn(img2, state, trained_state)
        return next_state["estimates"][:, -1][0]

    return (jax.jit(_step) if jit else _step), make_state

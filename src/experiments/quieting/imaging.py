"""Construct stateless image-pair estimators through FlowGym."""

from collections.abc import Callable
from typing import Any

import jax
from flowgym.make import make_estimator

PairEstimator = Callable[[jax.Array, jax.Array], jax.Array]


def make_pair_estimator(config: dict[str, Any], size: int) -> PairEstimator:
    """Construct a stateless image-pair estimate through FlowGym's API.

    Args:
        config: Estimator configuration accepted by make_estimator.
        size: Square camera resolution.

    Returns:
        Compiled displacement estimator in pixel x/y units.
    """
    trained, create_state, estimate, _ = make_estimator(
        estimator_config=config,
        image_shape=(1, size, size),
        estimate_shape=(1, size, size, 2),
        rng=0,
    )

    @jax.jit
    def pair(previous: jax.Array, current: jax.Array) -> jax.Array:
        state = create_state(previous[None], jax.random.PRNGKey(0))
        state, _ = estimate(current[None], state, trained)
        return state["estimates"][0, -1]

    return pair

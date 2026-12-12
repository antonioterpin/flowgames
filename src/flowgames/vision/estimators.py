"""FlowGym estimator construction for streaming and independent image pairs."""

from collections.abc import Callable
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
from flowgym import Estimator
from flowgym.common.base.trainable_state import EstimatorTrainableState
from flowgym.make import make_estimator
from flowgym.types import CompiledComputeEstimateFn, CompiledCreateStateFn

PairEstimator = Callable[[jax.Array, jax.Array], jax.Array]
PairChoiceEstimator = Callable[
    [jax.Array, jax.Array], tuple[jax.Array, jax.Array]
]


def make_flow_estimator(
    config: dict[str, Any], image_shape: tuple[int, ...]
) -> tuple[
    EstimatorTrainableState,
    CompiledCreateStateFn,
    CompiledComputeEstimateFn,
    Estimator,
]:
    """Build a FlowGym estimator with its configured output geometry.

    A trained estimator (e.g. an ART of PIV router) names its checkpoint
    in the config's top-level ``load_from`` -- a directory or a
    ``wandb://`` URI, restored by FlowGym (``load_mode`` picks
    ``params_only`` or ``resume``). The trained input shape must match
    ``image_shape``.

    Args:
        config: Estimator configuration accepted by FlowGym.
        image_shape: Batched image shape (B, H, W).

    Returns:
        Trained state, state initializer, estimate function and model.
    """
    cfg = config.get("config", {})
    flow_shape = (*image_shape, 2)
    # The first image resize or crop determines the estimator grid; an output
    # resize takes precedence. Temporal processing must use this same grid.
    for steps, resizes in (
        (cfg.get("preprocess", []), ("resize_image", "crop_special")),
        (cfg.get("postprocess", []), ("resize_flow",)),
    ):
        for step in steps:
            if step["name"] in resizes:
                flow_shape = (
                    image_shape[0],
                    step["target_height"],
                    step["target_width"],
                    2,
                )
                break
    return make_estimator(
        estimator_config=config,
        image_shape=image_shape,
        estimate_shape=flow_shape,
        load_from=config.get("load_from"),
    )


@overload
def make_pair_estimator(
    config: dict[str, Any],
    image_shape: tuple[int, int],
    *,
    return_choice: Literal[False] = False,
) -> PairEstimator: ...


@overload
def make_pair_estimator(
    config: dict[str, Any],
    image_shape: tuple[int, int],
    *,
    return_choice: Literal[True],
) -> PairChoiceEstimator: ...


def make_pair_estimator(
    config: dict[str, Any],
    image_shape: tuple[int, int],
    *,
    return_choice: bool = False,
) -> PairEstimator | PairChoiceEstimator:
    """Build an independent-pair estimator using the core flow setup.

    Args:
        config: Estimator configuration accepted by FlowGym.
        image_shape: Camera height and width.
        return_choice: Include the selected library index (zero for fixed DIS).

    Returns:
        Compiled displacement estimator in pixel x/y units. Each call starts
        fresh history so estimates do not depend on previously supplied pairs.
    """
    trained, create_state, estimate, _ = make_flow_estimator(
        config, (1, *image_shape)
    )

    @jax.jit
    def pair(previous: jax.Array, current: jax.Array):
        state = create_state(previous[None], jax.random.PRNGKey(0))
        state, _ = estimate(current[None], state, trained)
        flow = state["estimates"][0, -1]
        if return_choice:
            choice = state.get("choices", jnp.zeros(1, dtype=jnp.int32))
            return flow, choice.reshape(-1)[0]
        return flow

    return pair

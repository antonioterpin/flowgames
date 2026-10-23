"""SynthPix particle rendering and the configured FlowGym estimator library."""

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flowgym.make import make_estimator
from synthpix.generate import img_gen_from_data

from .config import IMAGE_BIT_DEPTH, Camera

PairEstimator = Callable[[jax.Array, jax.Array], jax.Array]


class Renderer:
    """Render persistent particles with periodic halo copies."""

    def __init__(self, camera: Camera) -> None:
        """Set image formation parameters.

        Args:
            camera: Camera calibration and particle appearance.

        Raises:
            ValueError: If the halo cannot contain clipped particle copies.
        """
        if camera.pad <= 2 * int(3 * camera.diameter / 2):
            raise ValueError("Camera pad must exceed twice the particle radius")
        self.camera = camera

    def seed(self, seed: int) -> jax.Array:
        """Sample material particles once per episode.

        Args:
            seed: Independent image seed.

        Returns:
            Physical x/y tracer positions on [0, 2π)².
        """
        count = round(self.camera.density * self.camera.size**2)
        return jax.random.uniform(
            jax.random.PRNGKey(seed), (count, 2), maxval=2 * np.pi
        )

    @partial(jax.jit, static_argnums=0)
    def render(self, xy: jax.Array) -> jax.Array:
        """Render one quantized frame with fixed particle appearance.

        Args:
            xy: Unwrapped physical x/y positions.

        Returns:
            Float32 image in [0, 255], with row index increasing with y.
        """
        c = self.camera
        positions = (xy % (2 * np.pi)) * (c.size / (2 * np.pi))
        shifts = jnp.array(
            [(x * c.size, y * c.size) for x in [-1, 0, 1] for y in [-1, 0, 1]]
        )
        positions = (positions[None] + shifts[:, None] + c.pad).reshape(-1, 2)
        image = img_gen_from_data(
            positions[:, ::-1],
            (c.size + 2 * c.pad, c.size + 2 * c.pad),
            max_diameter=c.diameter,
            intensities=jnp.full((len(positions),), c.intensity),
            clip=False,
        )
        return jnp.round(
            jnp.clip(
                image[c.pad : c.pad + c.size, c.pad : c.pad + c.size],
                0,
                2**IMAGE_BIT_DEPTH - 1,
            )
        ).astype(jnp.float32)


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

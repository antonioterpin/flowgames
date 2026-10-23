"""Simulated camera rendering persistent material tracers with SynthPix."""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from synthpix.generate import img_gen_from_data

from flowgames.vision.camera import Camera, CameraConfig


@dataclass(frozen=True)
class ParticleCameraConfig:
    """Persistent Gaussian tracers rendered by SynthPix in eight-bit images.

    Attributes:
        size: Square image side in pixels.
        density: Mean particle count per pixel.
        diameter: Gaussian particle diameter in pixels.
        intensity: Peak intensity before clipping to [0, 255].
        pad: Discarded image halo in pixels.
    """

    size: int
    density: float
    diameter: float
    intensity: float
    pad: int


class ParticleCamera(Camera):
    """Render persistent particles with periodic halo copies."""

    hw = False

    def __init__(self, camera: ParticleCameraConfig) -> None:
        """Set image formation parameters.

        Args:
            camera: Camera calibration and particle appearance.

        Raises:
            ValueError: If the halo cannot contain clipped particle copies.
        """
        if camera.pad <= 2 * int(3 * camera.diameter / 2):
            raise ValueError("Camera pad must exceed twice the particle radius")
        self.camera = camera
        self._particles: jax.Array | None = None
        super().__init__(
            CameraConfig(image_width=camera.size, image_height=camera.size)
        )

    def seed(self, seed: int) -> jax.Array:
        """Sample material particles once per episode.

        Args:
            seed: Independent image seed.

        Returns:
            Physical x/y tracer positions on [0, 2*pi)^2.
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
                255,
            )
        ).astype(jnp.float32)

    def set_particles(self, particles: jax.Array) -> None:
        """Set physical tracer positions for the next exposure."""
        self._particles = particles

    def grab_image(self) -> np.ndarray:
        """Expose the tracer positions supplied by the water channel."""
        if self._particles is None:
            raise RuntimeError("No particle positions available for exposure")
        return np.asarray(self.render(self._particles), dtype=np.uint8)

    def _width(self) -> int:
        return self.camera.size

    def _height(self) -> int:
        return self.camera.size

    def close(self) -> None:
        """Release the current particle exposure."""
        self._particles = None

    def _set_loggers(self) -> None:
        """Use the camera's component loggers."""

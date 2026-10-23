"""Persistent material tracers exposed through the core camera interface."""

import jax.numpy as jnp
import numpy as np
import pytest

from flowgames.vision.sim.particles import ParticleCamera, ParticleCameraConfig


def test_particle_exposures() -> None:
    """Exposures preserve pixels and respond to material particle motion."""
    camera = ParticleCamera(
        ParticleCameraConfig(
            size=32, density=0.04, diameter=1.5, intensity=65, pad=16
        )
    )
    positions = camera.seed(10)
    camera.set_particles(positions)
    first = camera.grab_image()
    assert (
        first.shape == (camera.height, camera.width) == (32, 32)
    ), "Camera dimensions describe its exposure"
    assert first.dtype == np.uint8, "The camera supplies raw eight-bit pixels"
    assert not camera.hw, "Material rendering is a simulation backend"
    camera.set_particles(positions + jnp.array([0.1, 0.0]))
    moved = camera.grab_image()
    assert not np.array_equal(
        first, moved
    ), "Particle displacement changes the image"
    camera.set_particles(positions)
    np.testing.assert_array_equal(first, camera.grab_image())
    camera.close()
    with pytest.raises(RuntimeError, match="No particle positions"):
        camera.grab_image()

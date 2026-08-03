"""Unit tests for the ImagePublisher node.

These tests validate the ImagePublisher logic in isolation by mocking all
external dependencies (camera, estimators, TinyROS, filesystem, JAX).
The goal is to ensure correct wiring, guards, and data handling without
touching hardware, ROS, or ML models.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from flowgames.vision.publisher import ImagePublisher


class DummyCamera:
    """Minimal dummy camera implementation for ImagePublisher tests."""

    hw: bool = True

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialize the dummy camera."""
        self.callbacks_registered = False
        self.width = 256
        self.height = 256

    def start(self) -> None:
        """Begin acquisition (no-op)."""

    def register_callbacks(self, _: object) -> None:
        """Register callbacks (no-op, but tracked)."""
        self.callbacks_registered = True

    def grab_image(self) -> np.ndarray:
        """Return a dummy grayscale image."""
        return np.zeros((256, 256), dtype=np.uint8)

    def close(self) -> None:
        """Close the dummy camera (no-op)."""
        pass


def dummy_make_estimator(
    *,
    estimator_config: object,
    image_shape: tuple[int, ...],
    estimate_shape: tuple[int, ...],
) -> tuple[object, object, object, object]:
    """Dummy replacement for flowgym.make.make_estimator.

    Returns minimal state and functions sufficient to satisfy ImagePublisher
    initialization and warm-up calls.
    """
    trained_state: dict[str, object] = {}

    state = {
        "images": np.zeros((1, 1, *image_shape[-2:])),
        # Temporal buffer of estimates shaped from estimate_shape so the
        # publisher's [:, -1] slice yields the expected (1, H, W, C) field.
        "estimates": np.zeros((1, 1, *estimate_shape[1:])),
    }

    def create_state_fn(image: jnp.ndarray, _: object):
        """Create and return a dummy estimator state."""
        return state

    def compute_estimate_fn(*_: object):
        """Return the estimator state plus a placeholder aux value."""
        return state, None

    # Match make_estimator return signature: the 4th value is the model,
    # whose ``preprocessing_steps`` the publisher iterates over.
    return (
        trained_state,
        create_state_fn,
        compute_estimate_fn,
        SimpleNamespace(preprocessing_steps=[]),
    )


@pytest.fixture
def patch_image_publisher_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch all external dependencies used by ImagePublisher.

    This fixture ensures that no hardware, filesystem, TinyROS, or ML code
    is executed during tests.
    """
    monkeypatch.setattr(
        "flowgames.vision.publisher.get_camera",
        DummyCamera,
    )

    monkeypatch.setattr(
        "flowgames.vision.publisher.make_estimator",
        dummy_make_estimator,
    )

    monkeypatch.setattr(
        "flowgames.vision.publisher.gg.load_configuration",
        lambda *_: {},
    )

    # Prevent TinyNode from touching networking
    monkeypatch.setattr(
        "flowgames.component.ComponentNode.__init__",
        lambda self, *args, **kwargs: None,
    )

    monkeypatch.setattr(
        "flowgames.component.ComponentNode.publish",
        lambda *args, **kwargs: None,
    )


@pytest.fixture
def patch_image_publisher_for_real_estimators(monkeypatch) -> None:
    """Patch only hardware / ROS pieces, keep real estimators."""
    monkeypatch.setattr(
        "flowgames.vision.publisher.get_camera",
        DummyCamera,
    )

    monkeypatch.setattr(
        "flowgames.component.ComponentNode.__init__",
        lambda self, *args, **kwargs: None,
    )

    monkeypatch.setattr(
        "flowgames.component.ComponentNode.publish",
        lambda *args, **kwargs: None,
    )


@pytest.fixture
def dis_flow_estimator_config(tmp_path) -> str:
    """Create a valid DIS-JAX flow estimator config on disk."""
    cfg = {
        "estimator": "dis_jax",
        "estimate_type": "flow",
        "config": {
            "jit": True,
            "preset": 1,
            "patch_size": 19,
            "patch_stride": 3,
            "grad_desc_iters": 16,
            "var_refine_iters": 0,
            "use_mean_normalization": False,
            "use_spatial_propagation": False,
            "use_temporal_propagation": False,
            "start_level": 1,
            "levels": 3,
            "level_steps": 1,
            "output_full_res": True,
        },
    }

    path = tmp_path / "ff_estimator.yaml"
    with path.open("w") as f:
        yaml.safe_dump(cfg, f)

    return str(path)


@pytest.fixture
def seeding_estimator_config(tmp_path) -> str:
    """Create a valid estimator config for seeding density."""
    cfg = {
        "estimator": "simple",
        "estimate_type": "density",
        "config": {"jit": True, "threshold": 5},
    }

    path = tmp_path / "seeding_estimator.yaml"
    with path.open("w") as f:
        yaml.safe_dump(cfg, f)

    return str(path)


@pytest.fixture
def minimal_config() -> dict[str, object]:
    """Return a minimal valid configuration dictionary for ImagePublisher."""
    return {
        "info_topic": "/info",
        "command_topic": "/command",
        "first_episode_number": 0,
        "stop_topic": "/stop",
        "image_width": 256,
        "image_height": 256,
        "flow_width": 32,
        "flow_height": 32,
        "camera_config": {},
        "ff_estimator_config": "dummy",
        "seeding_estimator_config": "dummy",
    }


def test_image_publisher_init(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """ImagePublisher initializes its camera correctly."""
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )

    assert pub.camera is not None, "Camera should be initialized."


def test_image_publisher_uses_resolved_camera_dimensions(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """Full-sensor configs use the concrete dimensions exposed by the camera."""
    camera_config = minimal_config["camera_config"]
    assert isinstance(
        camera_config, dict
    ), "The test requires a mutable camera configuration."
    camera_config.update(image_width=None, image_height=None)

    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )

    assert pub.example_img.shape == (
        pub.camera.height,
        pub.camera.width,
    ), "Example image must use the camera's resolved dimensions."


def test_get_images_returns_pair(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """get_images returns a pair of images with the expected shape."""
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )

    # Seed the latest pair directly (the camera worker is not started with
    # autostart=False); this exercises get_images' return contract.
    pub._latest_image_pair = (
        np.zeros((256, 256), dtype=np.uint8),
        np.zeros((256, 256), dtype=np.uint8),
    )
    img1, img2 = pub.get_images()

    if img1 is None or img2 is None:
        pytest.fail("get_images returned None for one of the images.")

    assert img1.shape == (256, 256), "First image has incorrect shape."
    assert img2.shape == (256, 256), "Second image has incorrect shape."


def test_publish_images_shape_check(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """publish_images raises if the image pair has an invalid shape."""
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )

    bad = np.zeros((256, 256))
    with pytest.raises(ValueError):
        pub.publish_images(topic="/img", image_pair=bad)


def test_publish_flow_resizes(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """publish_flow resizes smaller flow fields to the configured grid.

    Captures the payload handed to the underlying ``publish`` and asserts
    the flow was resized to the configured ``flow_height x flow_width``
    grid (32 x 32 in ``minimal_config``) before publication.
    """
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )

    published: list[tuple[str, np.ndarray]] = []

    def capture_publish(
        self: object, *, topic: str, message: np.ndarray
    ) -> None:
        published.append((topic, message))

    monkeypatch.setattr(
        "flowgames.component.ComponentNode.publish", capture_publish
    )

    flow = np.ones((16, 16, 2), dtype=np.float32)
    pub.publish_flow(topic="/flow", flow=flow)

    assert len(published) == 1, (
        "publish_flow must publish exactly one message, "
        f"published {len(published)}."
    )
    topic, message = published[0]
    assert topic == "/flow", f"Flow published on wrong topic {topic!r}."
    assert message.shape == (32, 32, 2), (
        "publish_flow must resize the flow to the configured "
        f"flow_height x flow_width grid (32, 32, 2); got {message.shape}."
    )


def test_compute_flow_disabled_raises(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """compute_flow raises if flow publishing is disabled."""
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        pub_flow=False,
        autostart=False,
    )

    img = jnp.zeros((256, 256))
    with pytest.raises(RuntimeError):
        pub.compute_flow(img, img)


def test_compute_flow_real_estimator_shapes(
    patch_image_publisher_for_real_estimators: None,
    minimal_config: dict[str, object],
    dis_flow_estimator_config: str,
    seeding_estimator_config: str,
) -> None:
    """ImagePublisher computes a real flow field with correct shape."""
    minimal_config["ff_estimator_config"] = dis_flow_estimator_config
    minimal_config["seeding_estimator_config"] = seeding_estimator_config

    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        pub_seeding_density=False,
        autostart=False,
    )

    img1 = jnp.ones((256, 256), dtype=jnp.float32)
    img2 = jnp.ones((256, 256), dtype=jnp.float32)

    flow = pub.compute_flow(img1, img2)

    # compute_flow resizes the estimate to the configured flow grid
    # (flow_width/height = 32 in minimal_config).
    assert flow.shape == (32, 32, 2), "Flow must match the configured size."


def test_compute_seeding_density_real_estimator_shapes(
    patch_image_publisher_for_real_estimators: None,
    minimal_config: dict[str, object],
    dis_flow_estimator_config: str,
    seeding_estimator_config: str,
) -> None:
    """ImagePublisher computes seeding density with correct shape."""
    minimal_config["seeding_estimator_config"] = seeding_estimator_config
    minimal_config["ff_estimator_config"] = dis_flow_estimator_config

    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        pub_flow=False,
        autostart=False,
    )

    img1 = jnp.ones((256, 256), dtype=jnp.float32)
    img2 = jnp.ones((256, 256), dtype=jnp.float32)

    seeding = pub.compute_seeding_density(img1, img2)

    assert seeding.shape == (1,), "Seeding density output must have shape (1,)."


def test_per_frame_path_is_cycle_free(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """Guard the camera worker's ``gc.disable()`` assumption.

    The worker disables the cyclic collector because its per-frame churn
    (compute + publish) is meant to be cycle-free. If a change introduces a
    reference cycle there, with GC off it leaks instead of being reclaimed. We
    run the per-frame path with GC disabled and assert the collector then finds
    nothing -- i.e. refcounting already reclaimed everything (no cycle).

    All three per-frame streams that run under ``gc.disable()`` are exercised:
    image (publish_images), flow (compute_flow + publish_flow), and seeding
    density (compute_seeding_density + publish_seeding_density).
    """
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )
    img = jnp.zeros((256, 256), dtype=jnp.float32)
    image_pair = np.zeros((256, 256, 2), dtype=np.uint8)
    flow = np.ones((16, 16, 2), dtype=np.float32)
    seeding_density = np.ones((1,), dtype=np.float32)

    def one_frame() -> None:
        pub.compute_flow(img, img)
        pub.compute_seeding_density(img, img)
        pub.publish_images(topic="/img", image_pair=image_pair)
        pub.publish_flow(topic="/flow", flow=flow)
        pub.publish_seeding_density(
            topic="/seeding_density", seeding_density=seeding_density
        )

    one_frame()  # warm up; first-call allocations are not steady-state churn

    gc.collect()
    gc.disable()
    try:
        for _ in range(10):
            one_frame()
        leaked = gc.collect()
    finally:
        gc.enable()

    assert leaked == 0, (
        f"the per-frame path created {leaked} object(s) reclaimable only by "
        "the cyclic GC (a reference cycle); the camera worker runs with "
        "gc.disable(), so these would leak -- break the cycle."
    )

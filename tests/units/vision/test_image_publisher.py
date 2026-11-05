"""Unit tests for the ImagePublisher node.

These tests validate the ImagePublisher logic in isolation by mocking all
external dependencies (camera, estimators, TinyROS, filesystem, JAX).
The goal is to ensure correct wiring, guards, and data handling without
touching hardware, ROS, or ML models.
"""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from flowgames.environment.types import FlowGamesCmd
from flowgames.vision.publisher import ImagePublisher


class FakeHwCamera:
    """Duck-typed hardware camera stand-in for ImagePublisher tests.

    Distinct from ``FakeCameraSim`` in test_camera_base: this one only
    mimics the attributes/methods ImagePublisher reads off ``get_camera``'s
    result, without subclassing ``Camera``.
    """

    hw: bool = True

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialize the fake camera."""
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
    load_from: str | None = None,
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
        FakeHwCamera,
    )

    monkeypatch.setattr(
        "flowgames.vision.publisher.make_estimator",
        dummy_make_estimator,
    )
    monkeypatch.setattr(
        "flowgames.vision.estimators.make_estimator",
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
        FakeHwCamera,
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
    pub._latest_images = (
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
    with pytest.raises(ValueError, match=r"must have shape \(H, W, 2\)"):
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


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [(None, None), ({}, None), ({"q_values": [[0.25, 1.5]]}, [0.25, 1.5])],
)
def test_flow_logits_follow_the_router_q_values(
    patch_image_publisher_deps: None,
    monkeypatch: pytest.MonkeyPatch,
    minimal_config: dict[str, object],
    metrics: dict | None,
    expected: list[float] | None,
) -> None:
    """A routing estimator's per-member scores of the last flow are exposed.

    ART of PIV returns its router's scores as the ``q_values`` metric (the
    logits, for a classification router); other estimators return none.
    """

    def make_estimator(*args: object, **kwargs: object) -> tuple:
        trained, create, compute, model = dummy_make_estimator(*args, **kwargs)

        def compute_with_metrics(*inputs: object) -> tuple:
            state, _ = compute(*inputs)  # type: ignore[operator]
            if metrics is None:
                return state, None
            return state, {k: jnp.asarray(v) for k, v in metrics.items()}

        return trained, create, compute_with_metrics, model

    for target in ("publisher", "estimators"):
        monkeypatch.setattr(
            f"flowgames.vision.{target}.make_estimator", make_estimator
        )
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )
    img = jnp.zeros((256, 256), dtype=jnp.float32)
    pub.compute_flow(img, img)

    logits = pub.flow_logits()
    if expected is None:
        assert (
            logits is None
        ), f"A non-routing estimator has no logits: {logits}"
    else:
        assert logits is not None, "A routing estimator must expose logits."
        np.testing.assert_allclose(logits, expected, err_msg="Router logits")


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

    The collector reports cycles created anywhere in the process during the
    measured window, not only by this thread: a daemon thread lingering from
    an earlier test in the same run (portal, logging) can deposit foreign
    cyclic garbage into the window. A cycle created by the frame path itself
    repeats in *every* window, so the guard runs up to three windows and one
    clean window proves the property; only garbage in every window fails.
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

    leaked_per_window: list[int] = []
    gc.collect()
    gc.disable()
    try:
        for _ in range(3):
            for _ in range(10):
                one_frame()
            leaked_per_window.append(gc.collect())
            if leaked_per_window[-1] == 0:
                break
    finally:
        gc.enable()

    assert leaked_per_window[-1] == 0, (
        "every window of the per-frame path created objects reclaimable "
        f"only by the cyclic GC ({leaked_per_window} per window); a leak "
        "repeating in every window is a reference cycle in the frame path "
        "itself, and the camera worker runs with gc.disable(), so it would "
        "leak -- break the cycle."
    )


# --------------------------------------------------------------------- #
# _camera_read_loop
# --------------------------------------------------------------------- #
class _ScriptedCamera:
    """Camera whose ``grab_image`` follows a script of values and errors.

    Each script entry is either an image (or ``None``) to return or an
    exception instance to raise, consumed one per ``grab_image`` call.
    Handing out the last entry fires ``on_last``, which clears the
    publisher's running flag: the loop exits only on that flag, so this
    is what makes a test run exactly the iterations its script describes.
    """

    def __init__(self, script: list[object]) -> None:
        """Store the grab script and count how often start() was called."""
        self._script = list(script)
        self.on_last: Callable[[], None] | None = None
        self.start_calls = 0
        self.grabs = 0

    def start(self) -> None:
        """Record acquisition start."""
        self.start_calls += 1

    def grab_image(self) -> object:
        """Return or raise the next scripted item."""
        self.grabs += 1
        item = self._script.pop(0)
        if not self._script and self.on_last is not None:
            self.on_last()
        if isinstance(item, Exception):
            raise item
        return item


def _read_loop_publisher(camera: _ScriptedCamera) -> ImagePublisher:
    """Build the minimum publisher state ``_camera_read_loop`` touches.

    The loop is a plain worker over the camera and the frame buffer, so
    it is driven directly rather than through the node's full
    construction (which builds JAX estimators from a config).
    """
    pub = object.__new__(ImagePublisher)
    pub.camera = camera  # type: ignore[assignment]
    pub.stopping = False
    pub._camera_running = True
    pub._camera_lock = threading.Lock()
    pub._latest_images = None
    pub._acquired_at = None
    pub._frame_seq = 0
    pub._camera_worker_error = None
    pub._last_acquisition_error = None
    pub._episodic_logger = MagicMock()

    def stop() -> None:
        pub._camera_running = False

    camera.on_last = stop
    return pub


def test_camera_read_loop_records_camera_start_failure() -> None:
    """A start exception becomes terminal worker state for the launcher."""
    logger = MagicMock()
    camera = _ScriptedCamera([])

    def fail_start() -> None:
        raise RuntimeError("camera unplugged")

    camera.start = fail_start  # type: ignore[method-assign]
    pub = _read_loop_publisher(camera)
    pub._episodic_logger = logger

    pub._camera_read_loop()

    assert (
        pub.camera_worker_error() == "camera start failed: camera unplugged"
    ), "The launcher needs the camera start exception as terminal context"
    assert (
        not pub._camera_running
    ), "The worker running flag must clear after camera start fails"
    assert logger.error.called, "Worker startup failure must reach Goggles"


def test_camera_read_loop_stores_each_grabbed_pair() -> None:
    """A successful pair lands in the buffer and bumps the sequence."""
    first = np.full((4, 4), 1, dtype=np.uint8)
    second = np.full((4, 4), 2, dtype=np.uint8)
    camera = _ScriptedCamera([first, second])
    pub = _read_loop_publisher(camera)

    pub._camera_read_loop()

    assert camera.start_calls == 1, "The loop must start acquisition once"
    assert (
        pub._latest_images is not None
    ), "A grabbed pair must land in the buffer."
    stored_first, stored_second = pub._latest_images
    np.testing.assert_array_equal(stored_first, first)
    np.testing.assert_array_equal(stored_second, second)
    assert (
        pub._frame_seq == 1
    ), f"A stored pair must bump the sequence, got {pub._frame_seq}"


@pytest.mark.parametrize("frames_per_grab", [1, 2])
def test_snapshot_keeps_the_first_frame_acquisition_time(
    monkeypatch: pytest.MonkeyPatch, frames_per_grab: int
) -> None:
    """Buffering and a later second frame must not advance capture time."""
    frames: list[object] = [np.full((4, 4), i) for i in range(frames_per_grab)]
    pub = _read_loop_publisher(_ScriptedCamera(frames))
    pub.frames_per_grab = frames_per_grab
    timestamps = iter([129.8, 129.9, 130.1][: frames_per_grab + 1])
    monkeypatch.setattr(
        "flowgames.vision.publisher.time.perf_counter", lambda: next(timestamps)
    )

    pub._camera_read_loop()
    monkeypatch.setattr(
        "flowgames.vision.publisher.time.perf_counter", lambda: 131.0
    )
    sequence, images, acquired_at = pub.get_image_snapshot()

    assert sequence == 1, "The timestamp must describe the completed grab."
    assert acquired_at == 129.9, "Capture time belongs to the first frame."
    for image, frame in zip(images, frames, strict=True):
        assert image is frame, "The timestamp must travel with its frames."


def test_camera_read_loop_keeps_going_after_a_grab_failure() -> None:
    """A failed grab is warned about and retried, not fatal.

    A single dropped frame must not take the worker down: the next
    iteration has to produce a usable pair.
    """
    logger = MagicMock()
    good = np.full((4, 4), 7, dtype=np.uint8)
    camera = _ScriptedCamera([RuntimeError("USB hiccup"), good, good])
    # Iteration 1 raises on its first grab; iteration 2 grabs the pair.
    pub = _read_loop_publisher(camera)
    pub._episodic_logger = logger

    pub._camera_read_loop()

    assert pub._frame_seq == 1, "Only the successful iteration may count"
    assert (
        pub._latest_images is not None
    ), "The retry after a failed grab must still store its pair."
    warnings = " ".join(str(c[0][0]) for c in logger.warning.call_args_list)
    assert (
        "failed to grab image pair" in warnings
    ), f"A failed grab must be warned about, got {warnings}"
    assert (
        "USB hiccup" in warnings
    ), f"The warning must carry the underlying cause, got {warnings}"


def test_camera_read_loop_stays_silent_about_failures_while_stopping() -> None:
    """Grab errors during shutdown are expected, so they are not warned about.

    Closing the camera makes the in-flight grab fail; warning about it
    would report normal shutdown as a fault.
    """
    logger = MagicMock()
    camera = _ScriptedCamera([RuntimeError("camera closed")])
    pub = _read_loop_publisher(camera)
    pub._episodic_logger = logger

    original = camera.grab_image

    def grab_while_stopping() -> object:
        pub.stopping = True
        return original()

    camera.grab_image = grab_while_stopping  # type: ignore[method-assign]

    pub._camera_read_loop()

    assert (
        logger.warning.mock_calls == []
    ), "A grab that fails because the node is stopping is not a fault"
    assert pub._frame_seq == 0, (
        "A grab failing during shutdown must store nothing, got"
        f" {pub._frame_seq}"
    )


@pytest.mark.parametrize(
    ("script", "expected_fragment"),
    [
        pytest.param(
            [None, np.zeros((4, 4), dtype=np.uint8)],
            "image1 is None",
            id="first-missing",
        ),
        pytest.param(
            [np.zeros((4, 4), dtype=np.uint8), None],
            "image2 is None",
            id="second-missing",
        ),
        pytest.param([None, None], "image1 is None", id="both-missing"),
    ],
)
def test_camera_read_loop_discards_an_incomplete_pair(
    script: list[object],
    expected_fragment: str,
) -> None:
    """A pair with a missing image is dropped rather than published.

    ``grab_image`` returning ``None`` is a silent failure -- storing the
    half-pair would hand the estimator a ``None`` frame later.
    """
    logger = MagicMock()
    camera = _ScriptedCamera(script)
    pub = _read_loop_publisher(camera)
    pub._episodic_logger = logger

    pub._camera_read_loop()

    assert pub._latest_images is None, "An incomplete pair must be dropped"
    assert pub._frame_seq == 0, (
        "An incomplete pair must be dropped, not published, got"
        f" {pub._frame_seq}"
    )
    warnings = " ".join(str(c[0][0]) for c in logger.warning.call_args_list)
    assert (
        expected_fragment in warnings
    ), f"The dropped pair must be warned about, got {warnings}"


def test_camera_read_loop_does_not_start_when_already_stopping() -> None:
    """A worker launched during shutdown grabs nothing."""
    camera = _ScriptedCamera([])
    pub = _read_loop_publisher(camera)
    pub.stopping = True

    pub._camera_read_loop()

    assert camera.grabs == 0, (
        "A worker launched during shutdown must grab nothing, got"
        f" {camera.grabs}"
    )
    assert pub._frame_seq == 0, (
        "A worker launched during shutdown must store nothing, got"
        f" {pub._frame_seq}"
    )


def test_episode_commands_mark_the_cameras_episodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The camera hears each episode's start, numbered, and its stop.

    The stop reaches it before the node moves on to the next episode's
    number, so both marks carry the episode they belong to.
    """
    marks: list[tuple[str, int]] = []
    pub = object.__new__(ImagePublisher)
    pub.info_topic = "system.info"
    pub.name = "netcam"
    pub.episode_number = 7
    pub.publish = MagicMock(return_value=[])  # type: ignore[method-assign]
    pub.set_loggers = MagicMock()  # type: ignore[method-assign]
    pub.camera = MagicMock()  # type: ignore[assignment]
    pub.camera.start_episode.side_effect = lambda n: marks.append(("start", n))
    pub.camera.stop_episode.side_effect = lambda: marks.append(
        ("stop", pub.episode_number)
    )
    monkeypatch.setattr(
        "flowgames.component.start_episode_logging", MagicMock()
    )
    monkeypatch.setattr("flowgames.component.stop_episode_logging", MagicMock())

    pub.on_cmd(
        {"command": "start_episode", "data": {"episode_start_time": 1.0}}
    )
    pub.on_cmd({"command": "stop_episode"})

    assert marks == [
        ("start", 7),
        ("stop", 7),
    ], f"Episode 7's start and stop, got {marks}"
    assert pub.episode_number == 8, "Then the node moves on to episode 8"


def test_camera_read_loop_grabs_one_frame_at_a_time_when_asked() -> None:
    """Single-frame acquisition: each grab is one frame, stored alone."""
    first = np.full((4, 4), 1, dtype=np.uint8)
    second = np.full((4, 4), 2, dtype=np.uint8)
    camera = _ScriptedCamera([first, second])
    pub = _read_loop_publisher(camera)
    pub.frames_per_grab = 1

    pub._camera_read_loop()

    assert (
        pub._frame_seq == 2
    ), f"Each frame is a grab of its own, got {pub._frame_seq}"
    images = pub.get_images()
    assert len(images) == 1, f"One frame per grab, got {len(images)}"
    np.testing.assert_array_equal(images[0], second)


@pytest.mark.parametrize(
    ("frames_per_grab", "warned"),
    [pytest.param(2, True, id="pair"), pytest.param(1, False, id="single")],
)
def test_only_a_slow_pair_is_warned_about(
    monkeypatch: pytest.MonkeyPatch, frames_per_grab: int, warned: bool
) -> None:
    """The pair timing warning is for PIV pairs, not a camera asked slowly."""
    clock = iter(float(t) for t in range(100))
    monkeypatch.setattr(
        "flowgames.vision.publisher.time.perf_counter", lambda: next(clock)
    )
    logger = MagicMock()
    frame = np.zeros((4, 4), dtype=np.uint8)
    camera = _ScriptedCamera([frame] * (2 * frames_per_grab))
    pub = _read_loop_publisher(camera)
    pub.frames_per_grab = frames_per_grab
    pub._episodic_logger = logger

    pub._camera_read_loop()

    warnings = " ".join(str(c[0][0]) for c in logger.warning.call_args_list)
    assert (
        "camera pair dt" in warnings
    ) is warned, (
        f"Grabs a second apart: warned={warned} expected, got {warnings!r}"
    )


def test_camera_read_loop_drops_a_missing_single_frame() -> None:
    """A single grab returning nothing is warned about and not stored."""
    logger = MagicMock()
    camera = _ScriptedCamera([None])
    pub = _read_loop_publisher(camera)
    pub.frames_per_grab = 1
    pub._episodic_logger = logger

    pub._camera_read_loop()

    assert pub._latest_images is None, "A missing frame must be dropped"
    assert pub._frame_seq == 0, f"Nothing stored, got {pub._frame_seq}"
    warnings = " ".join(str(c[0][0]) for c in logger.warning.call_args_list)
    assert "image is None" in warnings, f"Warned about, got {warnings}"


@pytest.mark.parametrize(
    ("frames_per_grab", "before_first"),
    [pytest.param(None, (None, None), id="pair"), pytest.param(1, (None,))],
)
def test_get_images_has_one_place_per_frame_before_the_first_grab(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    frames_per_grab: int | None,
    before_first: tuple[None, ...],
) -> None:
    """A pair by default, as before; one frame when the config says so."""
    if frames_per_grab is not None:
        minimal_config["frames_per_grab"] = frames_per_grab
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore
        config=minimal_config,
        autostart=False,
    )

    assert (
        pub.get_images() == before_first
    ), f"Expected {before_first}, got {pub.get_images()}"


class FakeGroundTruthCamera(FakeHwCamera):
    """Sim-like camera that knows the flow its frames were generated from."""

    hw = False

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialize with a fixed, known 32x32 flow field."""
        super().__init__(*args, **kwargs)
        y, x = np.mgrid[0:32, 0:32].astype(np.float32)
        self._gt = np.stack([x / 8.0, -y / 8.0], axis=-1)

    def ground_truth_flow(self) -> np.ndarray:
        """Return the camera's source flow field (H, W, 2)."""
        return self._gt


def _ground_truth_publisher(
    monkeypatch: pytest.MonkeyPatch,
    minimal_config: dict[str, object],
    camera_cls: type = FakeGroundTruthCamera,
) -> ImagePublisher:
    """Build an ImagePublisher wired to the ground_truth flow estimator."""
    monkeypatch.setattr(
        "flowgames.vision.publisher.get_camera",
        camera_cls,
    )
    config = dict(minimal_config)
    config["ff_estimator_config"] = {"estimator": "ground_truth"}
    return ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore[arg-type]
        config=config,
        autostart=False,
    )


def test_ground_truth_estimator_serves_the_camera_flow(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ground_truth estimator returns the sim camera's own flow.

    A zero-latency stand-in for the real estimator: sim rate-stress runs
    (e.g. 100 Hz vision topics) must not be bounded by flow-estimation
    compute, so compute_flow serves the known synthetic field directly.
    """
    pub = _ground_truth_publisher(monkeypatch, minimal_config)

    img = jnp.zeros((256, 256), dtype=jnp.float32)
    flow = np.asarray(pub.compute_flow(img, img))

    assert flow.shape == (
        32,
        32,
        2,
    ), f"expected the configured 32x32 flow grid, got {flow.shape}"
    np.testing.assert_allclose(
        flow,
        pub._gt_flow_fn(),
        err_msg="the served flow must be the camera's ground truth",
    )


def test_ground_truth_estimator_resizes_to_the_configured_grid(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ground-truth flow uses flow dimensions without a postprocess config."""
    minimal_config["flow_width"] = 16
    minimal_config["flow_height"] = 16
    pub = _ground_truth_publisher(monkeypatch, minimal_config)

    img = jnp.zeros((256, 256), dtype=jnp.float32)
    flow = np.asarray(pub.compute_flow(img, img))
    published: list[np.ndarray] = []

    def capture_publish(*, topic: str, message: np.ndarray) -> None:
        assert topic == "/flow", f"expected the flow topic, got {topic!r}"
        published.append(message)

    monkeypatch.setattr(pub, "publish", capture_publish)
    pub.publish_flow(topic="/flow", flow=flow)

    assert flow.shape == (
        16,
        16,
        2,
    ), f"expected the configured 16x16 flow grid, got {flow.shape}"
    assert (
        len(published) == 1
    ), "the resized ground-truth flow must be published"
    assert published[0].shape == (
        16,
        16,
        2,
    ), f"expected a published 16x16 flow grid, got {published[0].shape}"


def test_ground_truth_estimator_caches_the_resized_field(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unchanged ground-truth field is resized once, then served cached.

    This is the zero-latency contract: at a 100 Hz flow rate the per-tick
    cost must be a cache lookup, not a per-frame resize.
    """
    pub = _ground_truth_publisher(monkeypatch, minimal_config)

    img = jnp.zeros((256, 256), dtype=jnp.float32)
    first = pub.compute_flow(img, img)
    second = pub.compute_flow(img, img)

    assert (
        second is first
    ), "an unchanged ground-truth field must be served from the cache"


def test_ground_truth_estimator_requires_a_sim_camera(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A camera without ground truth (hardware) rejects the estimator."""
    with pytest.raises(ValueError, match="ground_truth"):
        _ground_truth_publisher(
            monkeypatch, minimal_config, camera_cls=FakeHwCamera
        )


def test_ground_truth_estimator_reset_state_is_a_noop(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """reset_state must not touch estimator state that does not exist."""
    pub = _ground_truth_publisher(monkeypatch, minimal_config)

    pub._on_cmd(FlowGamesCmd(command="reset_state"))

    img = jnp.zeros((256, 256), dtype=jnp.float32)
    assert np.asarray(pub.compute_flow(img, img)).shape == (
        32,
        32,
        2,
    ), "the ground-truth flow path must survive a reset_state command"


# ---- published flow-shape derivation ----------------------------------------


def _publisher_with(
    minimal_config: dict[str, object], **edits: object
) -> ImagePublisher:
    """An ImagePublisher over the minimal config with the given edits."""
    config = dict(minimal_config)
    config.update(edits)
    return ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore[arg-type]
        config=config,
        autostart=False,
    )


def test_flow_shape_prefers_the_configured_grid(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """Explicit flow_width/flow_height win over every derivation."""
    pub = _publisher_with(
        minimal_config,
        ff_estimator_config={
            "estimator": "dis_jax",
            "config": {
                "postprocess": [
                    {
                        "name": "resize_flow",
                        "target_height": 8,
                        "target_width": 8,
                    }
                ]
            },
        },
    )

    assert (pub.flow_height, pub.flow_width) == (
        32,
        32,
    ), "configured flow_width/flow_height must win over the estimator"


def test_flow_shape_follows_the_estimator_resize(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """Without config values the published grid is the final resize."""
    del minimal_config["flow_width"], minimal_config["flow_height"]
    pub = _publisher_with(
        minimal_config,
        ff_estimator_config={
            "estimator": "dis_jax",
            "config": {
                "preprocess": [
                    {
                        "name": "resize_image",
                        "target_height": 128,
                        "target_width": 96,
                    }
                ],
                "postprocess": [
                    {
                        "name": "resize_flow",
                        "target_height": 16,
                        "target_width": 24,
                    }
                ],
            },
        },
    )

    assert (pub.flow_height, pub.flow_width) == (
        16,
        24,
    ), "the published flow grid must follow the estimator's final resize"


def test_flow_shape_without_resizes_is_the_estimator_input(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
) -> None:
    """An estimator with a preprocess resize only delivers at that frame."""
    del minimal_config["flow_width"], minimal_config["flow_height"]
    pub = _publisher_with(
        minimal_config,
        ff_estimator_config={
            "estimator": "dis_jax",
            "config": {
                "preprocess": [
                    {
                        "name": "resize_image",
                        "target_height": 128,
                        "target_width": 96,
                    }
                ]
            },
        },
    )

    assert (pub.flow_height, pub.flow_width) == (
        128,
        96,
    ), "without a flow resize the grid is the estimator's input frame"


def test_flow_shape_defaults_to_the_camera_frame(
    patch_image_publisher_deps: None,
    minimal_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stepless estimator delivers flow at the camera's frame."""
    del minimal_config["flow_width"], minimal_config["flow_height"]
    pub = _ground_truth_publisher(monkeypatch, minimal_config)

    assert (pub.flow_height, pub.flow_width) == (
        pub.camera.height,
        pub.camera.width,
    ), "a stepless estimator must deliver flow at the camera frame"


def test_flow_average_is_causal_and_resets_each_episode(
    patch_image_publisher_deps, minimal_config
):
    """Average fresh fields without cross-episode history or padding."""
    minimal_config["flow_filter_configs"] = [
        {"type": "AverageFilter", "parameters": {"window_size": 3}}
    ]
    pub = ImagePublisher(
        name="img_pub",
        network_config=None,  # type: ignore[arg-type]
        config=minimal_config,
        autostart=False,
    )
    pattern = np.arange(512, dtype=np.float32).reshape(16, 16, 2) - 256
    fields = [pattern + offset for offset in (0, 3, 9, 18)]
    for i, raw in enumerate(fields):
        actual = pub.filter_flow(raw, episode_start_time=100.0)
        np.testing.assert_allclose(
            actual, np.mean(fields[max(0, i - 2) : i + 1], axis=0)
        )
    np.testing.assert_array_equal(
        pub.filter_flow(pattern, episode_start_time=200.0), pattern
    )
    np.testing.assert_array_equal(fields[0], pattern)
    pub.config.pop("flow_filter_configs")
    assert (
        pub.filter_flow(pattern, episode_start_time=300.0) is pattern
    ), "Filtering must be opt-in."


@pytest.mark.parametrize("frames_per_grab", [1, 2])
def test_atomic_image_snapshot_carries_matching_sequence(frames_per_grab):
    """Read sequence and every frame under the same camera lock."""
    pub = object.__new__(ImagePublisher)
    pub._camera_lock = threading.Lock()
    pub._frame_seq = 0
    pub.frames_per_grab = frames_per_grab
    pub._latest_images = None
    pub._acquired_at = None
    assert pub.get_image_snapshot() == (
        0,
        (None,) * frames_per_grab,
        None,
    ), "No frame must produce an empty snapshot."
    frames = tuple(np.full((3, 4), i) for i in range(frames_per_grab))
    pub._latest_images = frames
    pub._frame_seq = 7
    pub._acquired_at = 129.9
    seq, actual, acquired_at = pub.get_image_snapshot()
    assert seq == 7, "Sequence must describe the returned grab."
    assert actual is frames, "Keep the frames from this grab without copying."
    assert acquired_at == 129.9, "The timestamp must describe the same grab."

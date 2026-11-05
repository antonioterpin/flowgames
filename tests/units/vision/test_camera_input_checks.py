"""Tests for the camera launcher's config validator.

``input_checks`` runs its checks in the order the launcher depends on and
reports only the first failure, so the order decides which message a broken
config produces. These tests pin one message per guarded failure: argument
and key shape, the node's wiring in the network config, the scalar settings,
the publish/log toggle tables, the per-stream topics and rates, and the
flow, seeding, image and JAX settings.
"""

from collections.abc import Callable
from typing import Any

import pytest
from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

from flowgames.vision.utils import input_checks

NODE = "camera"
CMD_TOPIC = "/command"
INFO_TOPIC = "/info"
IMAGE_TOPIC = "/images"
FLOW_TOPIC = "/flow"
SEEDING_TOPIC = "/seeding"


def _network() -> TinyNetworkConfig:
    """Build a network where the camera node is fully wired."""
    published = (INFO_TOPIC, IMAGE_TOPIC, FLOW_TOPIC, SEEDING_TOPIC)
    return TinyNetworkConfig(
        nodes={
            NODE: TinyNodeDescription(port=5501, host="localhost"),
            "env": TinyNodeDescription(port=5502, host="localhost"),
        },
        connections={
            "env": {
                CMD_TOPIC: [TinySubscription(actor=NODE, cb_name="on_cmd")]
            },
            NODE: {
                topic: [TinySubscription(actor="env", cb_name="on_msg")]
                for topic in published
            },
        },
    )


def _valid_config() -> dict[str, Any]:
    """Return a config that publishes only the image stream."""
    return {
        "name": NODE,
        "command_topic": CMD_TOPIC,
        "info_topic": INFO_TOPIC,
        "sampling_hz": {"image": 20.0},
        "camera_config": {"image_width": 64, "image_height": 64},
        "image_topic": IMAGE_TOPIC,
        "image_width": 16,
        "image_height": 16,
        "publish": {"image": True},
        "log": {"image": False},
    }


def _flow_config() -> dict[str, Any]:
    """Return a config with the flow stream active and fully specified."""
    config = _valid_config()
    config.update(
        publish={"image": True, "flow": True},
        flow_topic=FLOW_TOPIC,
        sampling_hz={"image": 20.0, "flow": 20.0},
        ff_estimator_config={"estimator": "dis_jax"},
        flow_width=8,
        flow_height=8,
    )
    return config


def _seeding_config() -> dict[str, Any]:
    """Return a config with the seeding stream active and specified."""
    config = _valid_config()
    config.update(
        publish={"image": True, "seeding_density": True},
        seeding_density_topic=SEEDING_TOPIC,
        sampling_hz={"image": 20.0, "seeding_density": 20.0},
        seeding_estimator_config={"estimator": "simple"},
    )
    return config


def test_valid_config_passes() -> None:
    """The battery's baseline must itself be accepted."""
    input_checks(_valid_config(), _network())


def test_rejects_non_dict_config() -> None:
    """A config that is not a dict is rejected before anything is read."""
    with pytest.raises(ValueError, match="must be a dict"):
        input_checks("not-a-dict", _network())  # type: ignore[arg-type]


def test_rejects_non_network_config() -> None:
    """A network config of the wrong type is rejected."""
    with pytest.raises(ValueError, match="TinyNetworkConfig"):
        input_checks(_valid_config(), "not-a-network")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "key",
    ["name", "command_topic", "info_topic", "sampling_hz", "camera_config"],
)
def test_rejects_missing_required_key(key: str) -> None:
    """Every required key is reported when absent."""
    config = _valid_config()
    del config[key]

    with pytest.raises(ValueError, match="missing required keys"):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("name", "ghost", "not found in network_config nodes"),
        ("command_topic", "/absent", "subscribers for node"),
        ("info_topic", "/absent", "publishers for node"),
    ],
)
def test_rejects_unwired_node_or_topic(
    key: str, value: str, expected: str
) -> None:
    """The node and its command/info topics must exist in the network."""
    config = _valid_config()
    config[key] = value

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("seed", "zero", "'seed' must be an integer"),
        ("first_image_pair_timeout_s", True, "positive finite"),
        ("first_image_pair_timeout_s", -1.0, "positive finite"),
        ("first_image_pair_timeout_s", float("inf"), "positive finite"),
        ("first_image_optional", "yes", "'first_image_optional' must be a"),
        ("warmup_iters", 0, "'warmup_iters' must be a positive integer"),
        ("warmup_iters", "many", "'warmup_iters' must be a positive integer"),
        ("sampling_hz", {}, "non-empty"),
        ("sampling_hz", "fast", "non-empty"),
    ],
)
def test_rejects_invalid_scalar_setting(
    key: str, value: object, expected: str
) -> None:
    """Each scalar setting is checked for type and range."""
    config = _valid_config()
    config[key] = value

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("publish", "yes", "'publish' must be a dict"),
        ("log", "yes", "'log' must be a dict"),
        ("log_full_s", "yes", "'log_full_s' must be a dict"),
        ("publish", {"bogus": True}, "Invalid key 'bogus' in 'publish'"),
        ("log", {"bogus": True}, "Invalid key 'bogus' in 'log'"),
        ("log_full_s", {"bogus": 1.0}, "Allowed keys are 'image' and 'flow'"),
        ("publish", {"image": "yes"}, "'publish.image' must be a boolean"),
        ("log", {"image": "yes"}, "'log.image' must be a boolean"),
        ("log_full_s", {"image": -1}, "must be null or a positive number"),
        ("log_full_s", {"image": "x"}, "must be null or a positive number"),
        ("log_full_wandb", "no", "'log_full_wandb' must be a boolean"),
        ("log_full_at_s", "yes", "'log_full_at_s' must be a dict"),
        ("log_full_at_s", {"flow": 30.0}, "The allowed key is 'image'"),
        ("log_full_at_s", {"image": -1.0}, "must be null or a time of 0"),
        ("log_full_at_s", {"image": float("nan")}, "must be null or a time"),
        ("log_full_at_s", {"image": True}, "must be null or a time of 0"),
        ("log_full_at_s", {"image": "30"}, "must be null or a time of 0"),
        ("log_full_format", "gif", "'log_full_format' must be one of"),
        ("log_full_format", 3, "'log_full_format' must be one of"),
    ],
)
def test_rejects_invalid_stream_toggle(
    key: str, value: object, expected: str
) -> None:
    """The publish/log tables must name known streams and carry bools."""
    config = _valid_config()
    config[key] = value

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


@pytest.mark.parametrize(
    "key", ["image_topic", "flow_topic", "seeding_density_topic"]
)
def test_rejects_non_string_topic(key: str) -> None:
    """A topic name must be a string or absent."""
    config = _valid_config()
    config[key] = 5

    with pytest.raises(ValueError, match="must be a string or None"):
        input_checks(config, _network())


def test_rejects_no_active_stream() -> None:
    """At least one stream has to be published or logged."""
    config = _valid_config()
    config.update(publish={}, log={}, image_topic=None)

    with pytest.raises(ValueError, match="No active camera streams"):
        input_checks(config, _network())


def test_rejects_published_stream_without_topic() -> None:
    """Enabling a stream without naming its topic is rejected."""
    config = _valid_config()
    config["image_topic"] = None

    with pytest.raises(ValueError, match="'image_topic' is missing"):
        input_checks(config, _network())


def test_rejects_topic_absent_from_publishers() -> None:
    """A stream topic must be one this node publishes."""
    config = _valid_config()
    config["image_topic"] = "/unwired"

    with pytest.raises(ValueError, match="publishers for node"):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("sampling_hz", "expected"),
    [
        ({"image": -1.0}, "Must be a positive number"),
        ({"image": "fast"}, "Must be a positive number"),
        ({"image": 20.0, "bogus": 1.0}, "Invalid topic 'bogus'"),
        ({"flow": 20.0}, "is active but no rate is provided"),
    ],
)
def test_rejects_invalid_sampling_rate(
    sampling_hz: dict, expected: str
) -> None:
    """Every rate is positive and every active stream declares one."""
    config = _valid_config()
    config["sampling_hz"] = sampling_hz

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"ff_estimator_config": None}, "'ff_estimator_config' must be"),
        (
            {"flow_width": None},
            "'flow_width' and 'flow_height' must be both",
        ),
        ({"flow_width": 0}, "'flow_width' must be a positive integer"),
        ({"flow_height": -1}, "'flow_height' must be a positive integer"),
        ({"flow_input_width": 8}, "must be both specified or both omitted"),
        (
            {"flow_input_width": 0, "flow_input_height": 8},
            "'flow_input_width' must be a positive integer",
        ),
        (
            {"flow_input_width": 8, "flow_input_height": 0},
            "'flow_input_height' must be a positive integer",
        ),
    ],
)
def test_rejects_invalid_flow_settings(overrides: dict, expected: str) -> None:
    """The flow stream needs an estimator and a complete pair of shapes."""
    config = _flow_config()
    config.update(overrides)

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {"seeding_estimator_config": None},
            "'seeding_estimator_config' must be",
        ),
        (
            {"seeding_input_width": 8},
            "must be both specified or both omitted",
        ),
        (
            {"seeding_input_width": 0, "seeding_input_height": 8},
            "'seeding_input_width' must be a positive integer",
        ),
        (
            {"seeding_input_width": 8, "seeding_input_height": 0},
            "'seeding_input_height' must be a positive integer",
        ),
    ],
)
def test_rejects_invalid_seeding_settings(
    overrides: dict, expected: str
) -> None:
    """The seeding stream needs an estimator and a complete shape pair."""
    config = _seeding_config()
    config.update(overrides)

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"image_width": 0}, "'image_width' must be a positive integer"),
        ({"image_height": -3}, "'image_height' must be a positive integer"),
    ],
)
def test_rejects_invalid_image_settings(overrides: dict, expected: str) -> None:
    """A published image needs a positive integer size."""
    config = _valid_config()
    config.update(overrides)

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


def _single_frame_config() -> dict[str, Any]:
    """Return a config logging one frame per grab, published nowhere."""
    config = _valid_config()
    config.update(
        frames_per_grab=1,
        publish={"image": False},
        log={"image": True},
        log_full_s={"image": 30.0},
    )
    return config


def test_single_frames_logged_only_pass() -> None:
    """Single-frame acquisition: one frame per grab, logged, not sent."""
    input_checks(_single_frame_config(), _network())


def test_an_episode_image_alone_keeps_the_image_stream_active() -> None:
    """One JPEG an episode, nothing else: the image stream still runs."""
    config = _valid_config()
    config.update(
        frames_per_grab=1,
        publish={"image": False},
        log={"image": False},
        log_full_at_s={"image": 30.0},
        log_full_format="jpg",
    )

    input_checks(config, _network())


@pytest.mark.parametrize("value", [0, 3, 1.0, True, "1"])
def test_rejects_invalid_frames_per_grab(value: object) -> None:
    """A grab is a pair, as for PIV, or a single frame."""
    config = _single_frame_config()
    config["frames_per_grab"] = value

    with pytest.raises(ValueError, match="'frames_per_grab' must be 1 or 2"):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("make_config", "expected"),
    [
        pytest.param(_flow_config, "need image pairs", id="flow"),
        pytest.param(_seeding_config, "need image pairs", id="seeding"),
        pytest.param(_valid_config, "image topic carries pairs", id="publish"),
    ],
)
def test_rejects_single_frames_where_pairs_are_needed(
    make_config: Callable[[], dict[str, Any]], expected: str
) -> None:
    """Flow, seeding density and the image topic all work on pairs."""
    config = make_config()
    config["frames_per_grab"] = 1

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())


def test_rejects_non_dict_camera_config() -> None:
    """The camera block itself has to be a mapping."""
    config = _valid_config()
    config["camera_config"] = "basler"

    with pytest.raises(ValueError, match="'camera_config' must be a dict"):
        input_checks(config, _network())


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("preallocate", "yes", "'preallocate' must be a boolean"),
        ("preallocate_fraction", "half", "between 0.0 and 1.0"),
        ("preallocate_fraction", 2.0, "between 0.0 and 1.0"),
        ("gpu", "first", "'gpu' must be an integer"),
        ("gpu", -5, "must be -1 \\(CPU\\)"),
    ],
)
def test_rejects_invalid_jax_settings(
    key: str, value: object, expected: str
) -> None:
    """The JAX device and allocation settings are range-checked."""
    config = _valid_config()
    config[key] = value

    with pytest.raises(ValueError, match=expected):
        input_checks(config, _network())

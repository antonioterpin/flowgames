"""Optional density/quality publication uses the actual flow grid and domain."""

from typing import cast
from unittest.mock import MagicMock

import jax.numpy as jnp
import numpy as np
import pytest

from flowgames.vision.flow_diagnostics import validate_flow_diagnostics
from flowgames.vision.publisher import ImagePublisher


def make_publisher(config):
    """Construct only the publisher state exercised by the diagnostics path."""
    publisher = object.__new__(ImagePublisher)
    publisher.config = {"flow_diagnostics": config}
    publisher.pub_flow = True
    publisher.stopping = True
    publisher.flow_height = 8
    publisher.flow_width = 6
    publisher._ground_truth_flow = False
    publisher.ff_preprocess_fn = lambda img: img[:, 4:28, 6:24]
    publisher.publish = MagicMock()
    return publisher


def test_disabled_diagnostics_do_not_preprocess_or_copy():
    """Disabled companions must perform no extra image processing."""
    publisher = make_publisher({})
    publisher.ff_preprocess_fn = MagicMock(side_effect=AssertionError)
    publisher.publish_flow_diagnostics(
        jnp.zeros((1, 1)), jnp.zeros((1, 1)), np.zeros((1, 1, 2))
    )
    publisher.ff_preprocess_fn.assert_not_called()
    cast(MagicMock, publisher.publish).assert_not_called()


def test_diagnostics_use_preprocessing_and_final_grid():
    """Companions describe the cropped estimator domain and final grid."""
    publisher = make_publisher(
        {
            "density_topic": "/support",
            "correlation_topic": "/quality",
            "support": {"sigma": 0, "threshold": 12},
            "correlation": {"window_size": 3},
        }
    )
    image = np.random.default_rng(3).uniform(0, 30, (32, 32)).astype(np.float32)
    image[4:28, 6:15] = 40
    publisher.publish_flow_diagnostics(
        jnp.asarray(image), jnp.asarray(image), np.zeros((8, 6, 2))
    )
    calls = cast(MagicMock, publisher.publish).call_args_list
    assert len(calls) == 2, "Both requested companions must publish."
    density = calls[0].kwargs["message"]
    assert density.shape == (8, 6), "Density must use the final flow grid."
    np.testing.assert_array_equal(density[:, :3], 1)
    assert isinstance(density, np.ndarray), "Portal needs a NumPy array."
    assert density.dtype == np.float32, "Support must be float32."
    assert ((density >= 0) & (density <= 1)).all(), "Support must be bounded."
    quality = calls[1].kwargs["message"]
    assert quality.shape == (8, 6, 2), "Quality has correlation/valid channels."
    valid = quality[..., 1].astype(bool)
    assert valid.any(), "Textured in-frame windows must be valid."
    np.testing.assert_allclose(quality[..., 0][valid], 1, atol=1e-5)


def test_density_only_skips_correlation(monkeypatch):
    """Requesting support must not trigger correlation computation."""
    publisher = make_publisher({"density_topic": "/support"})
    correlation = MagicMock(side_effect=AssertionError)
    monkeypatch.setattr(
        "flowgames.vision.publisher.flow_pair_diagnostics", correlation
    )
    publisher.publish_flow_diagnostics(
        jnp.zeros((32, 32)), jnp.zeros((32, 32)), np.zeros((8, 6, 2))
    )
    correlation.assert_not_called()
    cast(MagicMock, publisher.publish).assert_called_once()


def test_diagnostics_reject_mismatched_flow_grid():
    """Reject a field that does not match the final published grid."""
    publisher = make_publisher({"density_topic": "/support"})
    with pytest.raises(ValueError, match="published flow grid"):
        publisher.publish_flow_diagnostics(
            jnp.zeros((32, 32)), jnp.zeros((32, 32)), np.zeros((4, 4, 2))
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"density_topic": "/support"},
        {"correlation_topic": "/quality"},
    ],
)
def test_config_requires_flow_publication_and_declared_topics(settings):
    """Companions require a published flow and declared network topic."""
    with pytest.raises(ValueError, match="flow publication"):
        validate_flow_diagnostics(settings, flow_published=False, topics={})
    with pytest.raises(ValueError, match="network"):
        validate_flow_diagnostics(settings, flow_published=True, topics={})
    validate_flow_diagnostics(
        settings,
        flow_published=True,
        topics={"/support": None, "/quality": None},
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"density_topic": 3},
        {"density_topic": ""},
        {"typo": 1},
        {"density_topic": "/support", "support": {"target_shape": (2, 2)}},
        {"density_topic": "/support", "support": None},
        {"density_topic": "/support", "support": {"sigma": -1}},
        {"density_topic": "/support", "support": {"border": -1}},
        {"density_topic": "/support", "support": {"threshold": float("nan")}},
        {
            "correlation_topic": "/quality",
            "correlation": {"min_variance": float("nan")},
        },
        {"correlation_topic": "/quality", "correlation": {"window_size": 4}},
    ],
)
def test_bad_configuration_fails_early(settings):
    """Invalid diagnostic options fail before camera startup."""
    with pytest.raises((ValueError, TypeError)):
        validate_flow_diagnostics(
            settings,
            flow_published=True,
            topics={"/support": None, "/quality": None},
        )

"""Publish-rate loading shared by the viewer-demo setups."""

from __future__ import annotations

from collections.abc import Mapping

from experiments.shared.composition import load_shared_config


def component_rates(
    topic_hz: float | None,
    components: Mapping[str, str],
) -> dict[str, float]:
    """Load the publish rates for vision and one setup's paced components.

    ``components`` maps the returned rate key to its shared component-config
    name. It lists only components with a ``sampling_hz`` used by the demo;
    components without a feedback cadence, such as v0's Apisqueen, are absent.

    Args:
        topic_hz: Override every returned rate with this value, or None to
            keep what each component config declares.
        components: Setup-specific rate key to shared config-name mapping.

    Returns:
        Mapping of setup-relevant publish-rate keys to rates in Hz.

    Raises:
        ValueError: If ``topic_hz`` is not positive.
    """
    vision_rates = dict(load_shared_config("vision")["sampling_hz"])
    rates = {
        "image": float(vision_rates["image"]),
        "flow": float(vision_rates["flow"]),
        **{
            key: float(load_shared_config(name)["sampling_hz"])
            for key, name in components.items()
        },
    }
    if topic_hz is not None:
        if topic_hz <= 0:
            raise ValueError(f"topic_hz must be positive, got {topic_hz}.")
        return {key: float(topic_hz) for key in rates}
    return rates

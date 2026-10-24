"""Policies available to the quieting collection and evaluation campaigns."""

BASELINES = (
    "ideal_pair",
    "specialist0",
    "specialist1",
    "reference",
    "whole_frame_oracle",
)
FIXED = {"specialist0": 0, "specialist1": 1, "reference": 2}

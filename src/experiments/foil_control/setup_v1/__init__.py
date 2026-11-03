r"""Foil control and search through a shared hardware/simulation environment.

An agent commands the foil and measures the load cell. ``FLOWGAMES_SIM``
selects device backends. Objective search uses the standard launcher:

.. code-block:: console

    $ FLOWGAMES_SIM=true uv run python -m \
        experiments.foil_control.setup_v1.run \
        agent=beacon agent.objective=lift_to_drag
"""

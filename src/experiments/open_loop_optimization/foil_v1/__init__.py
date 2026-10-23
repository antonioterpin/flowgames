r"""BEACON on the KSTX06plus morphing foil (setup v1).

BEACON fills the space of the load cell's lift and drag over the foil's
seven joint angles in as few poses as possible, then draws the boundary
of what it measured. ``campaign`` holds the campaign's box, wall and
evaluators; ``offline`` runs a campaign against the ``foil_force`` law.

Usage:

.. code-block:: console

    $ uv run --extra beacon --extra sim-foil python -m \
        experiments.open_loop_optimization.foil_v1.offline
"""

r"""Closed-loop foil control experiment (setup v1).

The KSTX06plus morphing foil's 7 joints, read by the load cell, in
simulation first. ``optimum`` finds the best pose for lift over drag
offline, the known answer the agents are checked against.

Usage:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.optimum
"""

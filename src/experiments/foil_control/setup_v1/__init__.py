r"""Closed-loop foil control experiment (setup v1).

An agent sets the KSTX06plus morphing foil's 7 joints and is scored by
the load cell under it. ``optimum`` searches offline for the pose with
the best lift over drag under the ``foil_force`` law.

Usage:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.optimum
"""

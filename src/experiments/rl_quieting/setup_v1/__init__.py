r"""Image-reward RL quieting experiment (setup v1).

A Dreamer agent commands the cylinders of drag_control's setup-v1 rig
(``cylinders=`` / ``propellers=`` groups, 1--6 cylinders) and is rewarded
by a function of the flow field the camera sees instead of the torque:

- ``reward=`` picks what is scored (``quieting``: mean speed;
  ``fluctuation``: unsteadiness; ``enstrophy``: rotation; ``mixing``: the
  opposite of quieting), and any ``reward.*`` key can be overridden.
- ``region=`` picks where (``full``, ``center``, ``downstream_half``, or
  ``region.boxes=[[x0,y0,x1,y1],...]`` in normalized image coordinates).
- ``agent.estimator`` picks the flow estimator; its ``vision.flow`` grid
  feeds both the observation and the reward.
- ``agent=oracle`` (sine) and ``agent=static`` (no motion, or a constant
  ``agent.sine.bias`` offset) are no-learning baselines on the same reward.
- ``agent.observations`` lists the optional observations (``flow``,
  ``torque``; the motor speeds and previous action are always observed).

Usage:

.. code-block:: console

    $ # Quiet the whole image with 3 cylinders
    $ GOGGLES_PORT=9474 CUDA_VISIBLE_DEVICES=0 uv run python -m \
        experiments.rl_quieting.setup_v1.run cylinders=three
    $ # Quiet the wake's unsteadiness in the right half, estimated by the
    $ # consensus estimator
    $ GOGGLES_PORT=9474 uv run python -m \
        experiments.rl_quieting.setup_v1.run \
        reward=fluctuation region=downstream_half \
        agent.estimator=admm_huber_dis
"""

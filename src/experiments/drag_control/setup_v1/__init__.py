r"""Closed-loop drag control experiment (setup v1).

A unified RL drag-control experiment that selects the agent (PPO or
Dreamer) via a Hydra ``agent=`` group, and the cylinder/propeller layout
via ``cylinders=`` and ``propellers=`` groups (1--6 cylinders, 1--3
propellers), mirroring ``open_loop_optimization``.

Usage:

.. code-block:: console

    $ # PPO, default 1 cylinder + 3 propellers
    $ GOGGLES_PORT=9472 CUDA_VISIBLE_DEVICES=0 uv run python -m \
        experiments.drag_control.setup_v1.run agent=ppo
    $ # Dreamer with flow field, 3 cylinders
    $ GOGGLES_PORT=9473 uv run python -m \
        experiments.drag_control.setup_v1.run \
        agent=dreamer cylinders=three \
        'agent.observations=[torque,flow,motor_speed,previous_action]'
    $ # Dreamer observing the ART of PIV router's flow (trained on the
    $ # cylinder collection, so on that camera crop; vision on GPU 3)
    $ GOGGLES_PORT=9473 CUDA_VISIBLE_DEVICES=0,1 uv run python -m \
        experiments.drag_control.setup_v1.run \
        agent=dreamer \
        'agent.observations=[torque,flow,motor_speed,previous_action]' \
        agent.estimator=art_of_piv_cylinder_rpm_photo \
        camera=cylinder_collection +vision.gpu=3
    $ # Multirun over modes
    $ GOGGLES_PORT=9472 uv run python -m \
        experiments.drag_control.setup_v1.run --multirun \
        agent=ppo mode=drag_reduction,drag_increase
"""

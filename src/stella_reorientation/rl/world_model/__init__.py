# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""World-model (WM-as-simulator) training for the pose_reach task.

Replaces PPO's real-physics rollouts with a learned transition model: physical
simulation only collects replay, and the actor is trained by backpropagating
through the frozen world model inside imagination.

Layout, and why the split is where it is:

``state``/``rotations``/``common``/``kinematics``
    Pure tensor machinery, no task names: the state vector, its deltas on SO(3),
    normalization helpers, and a differentiable forward-kinematics pass over the
    hand.
``task_spec``
    Everything task-shaped, **probed from the live environment config** rather
    than restated: term names, term widths, reward weights, contact channels.
    A second copy of a constant is a second thing that can drift.
``task_model``
    The stateful part of the MDP that imagination cannot borrow -- command
    recursion, the cage counter, the action EMA, PD torque -- because their
    inputs are synthetic there (goals are drawn, not observed).
``imagination_env``
    A tensor-backed stand-in for ``ManagerBasedRlEnv`` supplying *stateless
    reads* only, so the real ``mdp`` reward and observation functions run on
    predicted state through their normal ``func(env, ...)`` signature.
``sim_reader``
    The bridge the other way: labels and startup context out of the real env.
``parity_oracle``
    Recorded real rollouts, so "the port agrees with the simulator" is a test
    and not a judgement call.

This module deliberately imports nothing: importing the package must stay cheap
for the task registry and for tests that touch one file at a time.
"""

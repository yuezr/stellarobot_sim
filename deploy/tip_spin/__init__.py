# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Real-hand deployment for the tip-spin task (gaia20_nailong_tip_z).

Much thinner than ``deploy/reorient`` because the policy is **blind**: its
observation is three proprioceptive terms derived entirely from joint encoders.
There is no goal pose to inject, no AprilTag pipeline, no ZMQ vision bridge and
no observation-function swapping — all of which exist in the reorient deploy path
solely to feed the cube pose and goal quaternion to the policy.

What that removes, concretely, versus ``deploy/reorient/lib/real_hand_env_cfg.py``:
  * ``ExternalGoalCommandTermCfg``           -> no command manager at all
  * ``cube_pos_in_tag_from_zmq`` swap        -> policy never sees object state
  * ``goal_rot_err_6d_from_zmq`` swap        -> no goal
  * camera / AprilTag / cube-observer stack  -> not needed

The hardware driver (``Gaia20HandDriver``) and the ONNX policy wrapper are reused
unchanged from ``deploy/reorient/lib``.
"""

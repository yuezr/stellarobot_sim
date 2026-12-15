# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Agility ball in-hand grasp — saved START configuration for the tip-spin task.

This is the MEASURED, accepted starting setup for spinning the 敏捷球 (agility
ball) with the Gaia20 right hand: the hand Y-rotation, the 16-actuator joint
pose, and the object's initial (upright) pose.

Provenance: tuned interactively in `pose_editor --object agility_ball` and
accepted by `check_grasp --object agility_ball --pose-file` (the shipped gate:
passive hold >= the full 10 s test window AND >= 2 free fingers). The hand is
at R_y(-40°), unlike the nailong's -60° -- the ball is a small smooth sphere
and the downward-facing palm caging it at -40° is what measured 10 s hold with
free fingers.

Non-thumb ``joint_4`` is an MJCF equality polynomial of ``joint_3`` (a mimic
joint) -- it is NOT listed below; MuJoCo solves it. Only the 16 driven joints
(thumb has j1..j4; index/middle/ring/little have j1..j3) are commanded.

Contact params for the object live in ``agility_ball_cfg.py``.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg

# ---------------------------------------------------------------------------
# Hand root pose — rotated R_y(-40°) about world Y so the palm faces the object
# ---------------------------------------------------------------------------
AGILITY_BALL_HAND_Y_DEG = -40.0
AGILITY_BALL_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
# Quaternion (wxyz) for R_y(-40°): (cos(-20°), 0, sin(-20°), 0).
AGILITY_BALL_ROBOT_ROOT_ROT = (
  math.cos(math.radians(AGILITY_BALL_HAND_Y_DEG) / 2.0),
  0.0,
  math.sin(math.radians(AGILITY_BALL_HAND_Y_DEG) / 2.0),
  0.0,
)  # ≈ (0.93969, 0.0, -0.34202, 0.0)

# ---------------------------------------------------------------------------
# Hand joint angles — the 16 DRIVEN joints (regex-keyed, mjlab convention)
# ---------------------------------------------------------------------------
AGILITY_BALL_GRASP_JOINT_POS: dict[str, float] = {
  # Thumb — 4 independent joints (j4 is a real actuator)
  ".*_thumb_joint_1": 0.5236,
  ".*_thumb_joint_2": 0.2967,
  ".*_thumb_joint_3": 0.5655,
  ".*_thumb_joint_4": 0.6362,
  # Index — j4 mimic of j3 (omitted)
  ".*_index_joint_1": -0.3578,
  ".*_index_joint_2": 0.8657,
  ".*_index_joint_3": 0.7889,
  # Middle
  ".*_middle_joint_1": -0.1100,
  ".*_middle_joint_2": 0.6004,
  ".*_middle_joint_3": 0.7121,
  # Ring
  ".*_ring_joint_1": 0.1069,
  ".*_ring_joint_2": 1.0681,
  ".*_ring_joint_3": 0.6492,
  # Little
  ".*_little_joint_1": 0.2583,
  ".*_little_joint_2": 1.2287,
  ".*_little_joint_3": 0.9076,
}

AGILITY_BALL_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=AGILITY_BALL_ROBOT_ROOT_POS,
  rot=AGILITY_BALL_ROBOT_ROOT_ROT,
  joint_pos=AGILITY_BALL_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# ---------------------------------------------------------------------------
# Agility ball initial pose — upright, caged by the fingertips
# ---------------------------------------------------------------------------
AGILITY_BALL_OBJECT_INIT_POS = (-0.0369, 0.0170, 0.6495)
AGILITY_BALL_OBJECT_INIT_ROT = (1.0, 0.0, 0.0, 0.0)  # identity

AGILITY_BALL_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=AGILITY_BALL_OBJECT_INIT_POS,
  rot=AGILITY_BALL_OBJECT_INIT_ROT,
)

# Object keeps its authored size (scale 1.0): the accepted seed holds the REAL
# ball (~6.4 x 6.4 x 5.4 cm, 50 g). Unlike the nailong, whose v-grasp needed a
# 2.15x object to free a finger, the ball's sphere already gives fingers
# somewhere to push against.
AGILITY_BALL_SIZE_SCALE = 1.0

# The accepted seed's spin axis, in the object's own body frame (see
# ``SPIN_AXIS_LOCAL`` in the pose_editor dump). With identity object rotation
# this is the world +Z axis.
AGILITY_BALL_SPIN_AXIS_LOCAL = (0.0, 0.0, 1.0)
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Cylinder (圆柱) in-hand grasp — saved START configuration for tip-spin.

This is the starting hand+object setup for spinning a d=60 mm / h=60 mm, 60 g
printed hollow cylinder with the Gaia20 right hand. The authoritative grasp is
the ``cache/cylinder_initial_state.npy`` that ``pose_editor --object cylinder``
saves with the C key (same convention as ball/cube/dodecahedron/strawberry).
These constants are the reference snapshot of that tuned pose, kept so the pose
is visible in-repo without grepping binary.

The cylinder's symmetry axis is its local +Z (axis along Z, see
``cylinder_cfg.py``), so the commanded spin axis ``object +Z``
(``HORA_AXIS_BY_OBJECT``) is a ROLL about the cylinder's own axis — no curvature
to resist it, unlike a cube/dodecahedron face. Contact params for the object
live in ``cylinder_cfg.py``.

Non-thumb ``joint_4`` is an MJCF equality polynomial of ``joint_3`` (a mimic
joint) -- it is NOT listed below; MuJoCo solves it. Only the 16 driven joints
(thumb has j1..j4; index/middle/ring/little have j1..j3) are commanded.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg

# ---------------------------------------------------------------------------
# Hand root pose — R_y(-75°) about world Y so the palm faces the object
# ---------------------------------------------------------------------------
CYLINDER_HAND_Y_DEG = -75.0
CYLINDER_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
# Quaternion (wxyz) for R_y(-75°): (cos(-37.5°), 0, sin(-37.5°), 0).
CYLINDER_ROBOT_ROOT_ROT = (
  math.cos(math.radians(CYLINDER_HAND_Y_DEG) / 2.0),
  0.0,
  math.sin(math.radians(CYLINDER_HAND_Y_DEG) / 2.0),
  0.0,
)  # ≈ (0.793353, 0.0, -0.608761, 0.0)

# ---------------------------------------------------------------------------
# Hand joint angles — the 16 DRIVEN joints (regex-keyed, mjlab convention).
# Tuned in pose_editor/calibrate_grasp for the 60 mm cylinder — values genuinely
# differ from the cube seed (e.g. index_j2 1.4377 vs cube 1.1000, little_j2
# 1.2958 vs 0.6822).
# ---------------------------------------------------------------------------
CYLINDER_GRASP_JOINT_POS: dict[str, float] = {
  # Thumb — 4 independent joints (j4 is a real actuator)
  ".*_thumb_joint_1": 0.3090,
  ".*_thumb_joint_2": -0.3128,
  ".*_thumb_joint_3": 0.4250,
  ".*_thumb_joint_4": 0.2912,
  # Index — j4 mimic of j3 (omitted)
  ".*_index_joint_1": -0.0809,
  ".*_index_joint_2": 1.4377,
  ".*_index_joint_3": 0.6814,
  # Middle
  ".*_middle_joint_1": -0.0002,
  ".*_middle_joint_2": 1.1040,
  ".*_middle_joint_3": 0.2490,
  # Ring
  ".*_ring_joint_1": 0.0797,
  ".*_ring_joint_2": 1.0326,
  ".*_ring_joint_3": 0.3102,
  # Little
  ".*_little_joint_1": 0.0517,
  ".*_little_joint_2": 1.2958,
  ".*_little_joint_3": 0.4458,
}

CYLINDER_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=CYLINDER_ROBOT_ROOT_POS,
  rot=CYLINDER_ROBOT_ROOT_ROT,
  joint_pos=CYLINDER_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# ---------------------------------------------------------------------------
# Cylinder initial pose — tuned in pose_editor so the curved side rests against
# the fingers/fingertips, its +Z symmetry axis roughly along the command axis.
# ---------------------------------------------------------------------------
CYLINDER_OBJECT_INIT_POS = (-0.0893, 0.0005, 0.6240)
CYLINDER_OBJECT_INIT_ROT = (0.9955, -0.0570, 0.0079, -0.0756)

CYLINDER_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=CYLINDER_OBJECT_INIT_POS,
  rot=CYLINDER_OBJECT_INIT_ROT,
)

# Object keeps its authored size (scale 1.0 == d=60/h=60 mm) and 60 g mass.
CYLINDER_SIZE_SCALE = 1.0
CYLINDER_MASS_KG = 0.060
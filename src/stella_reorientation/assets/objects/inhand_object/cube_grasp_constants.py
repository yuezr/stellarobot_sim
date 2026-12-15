# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Cube (方块) in-hand grasp — saved START configuration for the tip-spin task.

This is the hand-tuned starting setup for spinning the 54 mm cube with the Gaia20
right hand: the hand Y-rotation, the 16-actuator joint pose, and the object's
initial pose. Provenance: tuned interactively in
``pose_editor --object cube --mass-kg 0.120`` and saved with the C key to
``cache/cube_initial_state.npy`` — that npy is the **active** source the cube env
config reads by default (mirroring the ball); these constants are the reference
snapshot of the same grasp, kept so the pose is visible in-repo without grepping
binary.

Non-thumb ``joint_4`` is an MJCF equality polynomial of ``joint_3`` (a mimic
joint) -- it is NOT listed below; MuJoCo solves it. Only the 16 driven joints
(thumb has j1..j4; index/middle/ring/little have j1..j3) are commanded.

Contact params for the object live in ``cube_cfg.py``.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg

# ---------------------------------------------------------------------------
# Hand root pose — R_y(-75°) about world Y so the palm faces the object
# ---------------------------------------------------------------------------
CUBE_HAND_Y_DEG = -75.0
CUBE_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
# Quaternion (wxyz) for R_y(-75°): (cos(-37.5°), 0, sin(-37.5°), 0).
CUBE_ROBOT_ROOT_ROT = (
  math.cos(math.radians(CUBE_HAND_Y_DEG) / 2.0),
  0.0,
  math.sin(math.radians(CUBE_HAND_Y_DEG) / 2.0),
  0.0,
)  # ≈ (0.793353, 0.0, -0.608761, 0.0)

# ---------------------------------------------------------------------------
# Hand joint angles — the 16 DRIVEN joints (regex-keyed, mjlab convention)
# ---------------------------------------------------------------------------
CUBE_GRASP_JOINT_POS: dict[str, float] = {
  # Thumb — 4 independent joints (j4 is a real actuator)
  ".*_thumb_joint_1": 0.2944,
  ".*_thumb_joint_2": -0.2096,
  ".*_thumb_joint_3": 0.6012,
  ".*_thumb_joint_4": 0.2131,
  # Index — j4 mimic of j3 (omitted)
  ".*_index_joint_1": -0.0511,
  ".*_index_joint_2": 1.1000,
  ".*_index_joint_3": 0.6404,
  # Middle
  ".*_middle_joint_1": -0.0382,
  ".*_middle_joint_2": 0.9944,
  ".*_middle_joint_3": 0.1614,
  # Ring
  ".*_ring_joint_1": 0.0026,
  ".*_ring_joint_2": 0.9249,
  ".*_ring_joint_3": 0.2927,
  # Little
  ".*_little_joint_1": 0.0769,
  ".*_little_joint_2": 0.6822,
  ".*_little_joint_3": 1.3917,
}

CUBE_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=CUBE_ROBOT_ROOT_POS,
  rot=CUBE_ROBOT_ROOT_ROT,
  joint_pos=CUBE_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# ---------------------------------------------------------------------------
# Cube initial pose — tilted slightly in the grasp (not identity)
# ---------------------------------------------------------------------------
CUBE_OBJECT_INIT_POS = (-0.096965, 0.002368, 0.621345)
CUBE_OBJECT_INIT_ROT = (0.989336, 0.037825, 0.131931, 0.04876)

CUBE_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=CUBE_OBJECT_INIT_POS,
  rot=CUBE_OBJECT_INIT_ROT,
)

# Object keeps its authored size (scale 1.0 == the 54 mm cube) and 120 g mass.
CUBE_SIZE_SCALE = 1.0
CUBE_MASS_KG = 0.120
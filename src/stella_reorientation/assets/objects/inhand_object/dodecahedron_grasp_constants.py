# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Dodecahedron (十二面体) in-hand grasp — saved START configuration for tip-spin.

This is the starting hand+object setup for spinning a 70 mm-circumsphere, 60 g
regular dodecahedron with the Gaia20 right hand. The dodecahedron is a bit larger
than the 54 mm cube (vertex radius 35 mm vs the cube's 27 mm half edge), so the
cube's tuned grasp is used as the SEED; the authoritative grasp is the
``cache/dodecahedron_initial_state.npy`` that ``pose_editor --object
dodecahedron`` saves with the C key (mirroring ball/cube). These constants are
the reference snapshot of that seed, kept so the pose is visible in-repo without
grepping binary.

Non-thumb ``joint_4`` is an MJCF equality polynomial of ``joint_3`` (a mimic
joint) -- it is NOT listed below; MuJoCo solves it. Only the 16 driven joints
(thumb has j1..j4; index/middle/ring/little have j1..j3) are commanded.

Contact params for the object live in ``dodecahedron_cfg.py``.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg

# ---------------------------------------------------------------------------
# Hand root pose — R_y(-75°) about world Y so the palm faces the object
# ---------------------------------------------------------------------------
DODECAHEDRON_HAND_Y_DEG = -75.0
DODECAHEDRON_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
# Quaternion (wxyz) for R_y(-75°): (cos(-37.5°), 0, sin(-37.5°), 0).
DODECAHEDRON_ROBOT_ROOT_ROT = (
  math.cos(math.radians(DODECAHEDRON_HAND_Y_DEG) / 2.0),
  0.0,
  math.sin(math.radians(DODECAHEDRON_HAND_Y_DEG) / 2.0),
  0.0,
)  # ≈ (0.793353, 0.0, -0.608761, 0.0)

# ---------------------------------------------------------------------------
# Hand joint angles — the 16 DRIVEN joints (regex-keyed, mjlab convention).
# Seed = the cube's tuned grasp (dodecahedron ≈ cube size). RE-TUNE, don't ship.
# ---------------------------------------------------------------------------
DODECAHEDRON_GRASP_JOINT_POS: dict[str, float] = {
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

DODECAHEDRON_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=DODECAHEDRON_ROBOT_ROOT_POS,
  rot=DODECAHEDRON_ROBOT_ROOT_ROT,
  joint_pos=DODECAHEDRON_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# ---------------------------------------------------------------------------
# Dodecahedron initial pose — tilted slightly in the grasp (seed from cube).
# The object centre is raised by +8.0 mm vs the cube seed so the 70 mm
# dodecahedron's lowest vertex clears the palm like the cube's bottom face did.
# ---------------------------------------------------------------------------
DODECAHEDRON_OBJECT_INIT_POS = (-0.096965, 0.002368, 0.629345)
DODECAHEDRON_OBJECT_INIT_ROT = (0.989336, 0.037825, 0.131931, 0.04876)

DODECAHEDRON_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=DODECAHEDRON_OBJECT_INIT_POS,
  rot=DODECAHEDRON_OBJECT_INIT_ROT,
)

# Object keeps its authored size (scale 1.0 == 70 mm circ sphere) and 60 g mass.
DODECAHEDRON_SIZE_SCALE = 1.0
DODECAHEDRON_MASS_KG = 0.060
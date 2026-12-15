# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Strawberry (草莓) in-hand grasp — saved START configuration for tip-spin.

This is the starting hand+object setup for spinning a 60 mm-diameter, 60 g
strawberry with the Gaia20 right hand. The strawberry is now a real base-to-tip
shape (48.2 x 46.3 x 58.1 mm at scale 1.0, height axis +Z) rescaled to a 60 mm
belly diameter (``STRAWBERRY_SIZE_SCALE``), so the old 46 mm near-spherical
berry's tuned grasp no longer fits: the cube's tuned grasp is still loaded as the
SEED only, to give ``pose_editor`` a sane starting point. The authoritative grasp
is the ``cache/strawberry_initial_state.npy`` that ``pose_editor --object
strawberry`` saves with the C key (mirroring ball/cube/dodecahedron). These
constants are the reference snapshot of that seed, kept so the pose is visible
in-repo without grepping binary.

Non-thumb ``joint_4`` is an MJCF equality polynomial of ``joint_3`` (a mimic
joint) -- it is NOT listed below; MuJoCo solves it. Only the 16 driven joints
(thumb has j1..j4; index/middle/ring/little have j1..j3) are commanded.

Contact params for the object live in ``strawberry_cfg.py``.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg

# ---------------------------------------------------------------------------
# Hand root pose — R_y(-75°) about world Y so the palm faces the object
# ---------------------------------------------------------------------------
STRAWBERRY_HAND_Y_DEG = -75.0
STRAWBERRY_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
# Quaternion (wxyz) for R_y(-75°): (cos(-37.5°), 0, sin(-37.5°), 0).
STRAWBERRY_ROBOT_ROOT_ROT = (
  math.cos(math.radians(STRAWBERRY_HAND_Y_DEG) / 2.0),
  0.0,
  math.sin(math.radians(STRAWBERRY_HAND_Y_DEG) / 2.0),
  0.0,
)  # ≈ (0.793353, 0.0, -0.608761, 0.0)

# ---------------------------------------------------------------------------
# Hand joint angles — the 16 DRIVEN joints (regex-keyed, mjlab convention).
# Seed = the cube's tuned grasp (near-spherical berry ≈ cube). The new berry is
# taller and rescaled to 60 mm, so RE-TUNE in pose_editor, don't ship.
# ---------------------------------------------------------------------------
STRAWBERRY_GRASP_JOINT_POS: dict[str, float] = {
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

STRAWBERRY_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=STRAWBERRY_ROBOT_ROOT_POS,
  rot=STRAWBERRY_ROBOT_ROOT_ROT,
  joint_pos=STRAWBERRY_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# ---------------------------------------------------------------------------
# Strawberry initial pose — tilted slightly in the grasp (seed from cube).
# The old 46 mm berry's centre sat at the cube's level; the rescaled berry is
# ~60 mm across and ~70 mm tall, so this seed is only a starting point.
# RE-TUNE in pose_editor, don't ship.
# ---------------------------------------------------------------------------
STRAWBERRY_OBJECT_INIT_POS = (-0.096965, 0.002368, 0.621345)
STRAWBERRY_OBJECT_INIT_ROT = (0.989336, 0.037825, 0.131931, 0.04876)

STRAWBERRY_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=STRAWBERRY_OBJECT_INIT_POS,
  rot=STRAWBERRY_OBJECT_INIT_ROT,
)

# Diameter 6 cm = 60 mm. Native widest cross-section (the "belly") is 49.48 mm;
# height (58.09 mm base-to-tip) scales with the same factor -> ~70 mm. Kept as a
# ratio so the diameter basis is visible (change one number, not a magic 1.213).
STRAWBERRY_NATIVE_DIAMETER_MM = 49.48
STRAWBERRY_TARGET_DIAMETER_MM = 60.0
STRAWBERRY_SIZE_SCALE = STRAWBERRY_TARGET_DIAMETER_MM / STRAWBERRY_NATIVE_DIAMETER_MM  # ≈ 1.213
STRAWBERRY_MASS_KG = 0.060
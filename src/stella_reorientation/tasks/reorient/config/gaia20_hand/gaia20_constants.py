# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 Hand reorient task-specific initial pose constants.

Mirrors the Gaia20 Hand constants in ``reorient_constants.py`` but with
joint angles adjusted for the Gaia20v2 hand's joint limits and geometry.
"""

from mjlab.entity import EntityCfg

# Robot root pose — palm rotated -110° around Y so palm faces up and slightly back
GAIA20_REORIENT_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
GAIA20_REORIENT_ROBOT_ROOT_ROT = (0.57358, 0.0, -0.81915, 0.0)

# Cube initial pose for the Gaia20 palm geometry.
GAIA20_REORIENT_CUBE_INIT_POS = (-0.0967, 0.0100, 0.5599)
GAIA20_REORIENT_CUBE_INIT_ROT = (1.0, 0.0, 0.0, 0.0)

GAIA20_REORIENT_CUBE_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=GAIA20_REORIENT_CUBE_INIT_POS,
  rot=GAIA20_REORIENT_CUBE_INIT_ROT,
)

# Hand joint angles (active keyframe) — forms a cup shape for cube holding.
# Thumb has 4 independent joints. The other fingers' joint_4 is mimic-linked
# to joint_3 in the MJCF equality constraints.
GAIA20_REORIENT_JOINT_POS: dict[str, float] = {
  ".*_thumb_joint_1": 0.0,
  ".*_thumb_joint_2": 0.35,
  ".*_thumb_joint_3": 0.6,
  ".*_thumb_joint_4": 0.6,
  ".*_index_joint_1": 0.0,
  ".*_index_joint_2": 0.8,
  ".*_index_joint_3": 0.8,
  ".*_index_joint_4": 0.5,
  ".*_middle_joint_1": 0.0,
  ".*_middle_joint_2": 0.8,
  ".*_middle_joint_3": 0.8,
  ".*_middle_joint_4": 0.5,
  ".*_ring_joint_1": 0.0,
  ".*_ring_joint_2": 0.8,
  ".*_ring_joint_3": 0.8,
  ".*_ring_joint_4": 0.5,
  ".*_little_joint_1": 0.3,
  ".*_little_joint_2": 0.8,
  ".*_little_joint_3": 0.8,
  ".*_little_joint_4": 0.5,
}

GAIA20_REORIENT_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=GAIA20_REORIENT_ROBOT_ROOT_POS,
  rot=GAIA20_REORIENT_ROBOT_ROOT_ROT,
  joint_pos=GAIA20_REORIENT_JOINT_POS,
  joint_vel={".*": 0.0},
)

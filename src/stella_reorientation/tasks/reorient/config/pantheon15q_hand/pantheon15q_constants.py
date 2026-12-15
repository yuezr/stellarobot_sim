# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Pantheon15Q Hand reorient task-specific initial pose constants.

Starting from Gaia20 V3 baseline poses — may need tuning for Pantheon geometry.
"""

from mjlab.entity import EntityCfg

PANTHEON15Q_REORIENT_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
PANTHEON15Q_REORIENT_ROBOT_ROOT_ROT = (0.57358, 0.0, -0.81915, 0.0)

PANTHEON15Q_REORIENT_CUBE_INIT_POS = (-0.0967, 0.0100, 0.5599)
PANTHEON15Q_REORIENT_CUBE_INIT_ROT = (1.0, 0.0, 0.0, 0.0)

PANTHEON15Q_REORIENT_CUBE_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=PANTHEON15Q_REORIENT_CUBE_INIT_POS,
  rot=PANTHEON15Q_REORIENT_CUBE_INIT_ROT,
)

PANTHEON15Q_REORIENT_JOINT_POS: dict[str, float] = {
  ".*_finger1_joint1": 0.0,
  ".*_finger1_joint2": 0.35,
  ".*_finger1_joint3": 0.6,
  ".*_finger1_joint4": 0.6,
  ".*_finger2_joint1": 0.0,
  ".*_finger2_joint2": 0.8,
  ".*_finger2_joint3": 0.8,
  ".*_finger2_joint4": 0.5,
  ".*_finger3_joint1": 0.0,
  ".*_finger3_joint2": 0.8,
  ".*_finger3_joint3": 0.8,
  ".*_finger3_joint4": 0.5,
  ".*_finger4_joint1": 0.0,
  ".*_finger4_joint2": 0.8,
  ".*_finger4_joint3": 0.8,
  ".*_finger4_joint4": 0.5,
  ".*_finger5_joint1": 0.3,
  ".*_finger5_joint2": 0.8,
  ".*_finger5_joint3": 0.8,
  ".*_finger5_joint4": 0.5,
}

PANTHEON15Q_REORIENT_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=PANTHEON15Q_REORIENT_ROBOT_ROOT_POS,
  rot=PANTHEON15Q_REORIENT_ROBOT_ROOT_ROT,
  joint_pos=PANTHEON15Q_REORIENT_JOINT_POS,
  joint_vel={".*": 0.0},
)

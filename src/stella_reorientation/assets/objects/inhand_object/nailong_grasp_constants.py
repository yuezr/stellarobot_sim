# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Nailong in-hand grasp — saved START configuration for the reorient task.

This is the human-tuned, verified starting setup for training the Gaia20 right
hand to reorient the nailong object: the hand Y-rotation, the 16-actuator joint
pose, and the object's initial (upright) pose that together let the fingertips
cage/hold the nailong. It is the single source of truth consumed by:

  * ``scripts/tools/calibrate_grasp.py`` (``USER_SEED`` imports from here)
  * the future nailong reorient env cfg (mirrors ``reorient_constants.py``)

Provenance (see prompt.md / calibrate_grasp notes):
  * hand rotated R_y(-60°) about the world Y axis (palm-toward-object).
  * Object UPRIGHT: identity quat; the nailong's tallest axis is Z (extents
    ~2.9 x 2.2 x 3.6 cm), so identity == "正放/竖直".
  * Non-thumb ``joint_4`` is an MJCF equality polynomial of ``joint_3`` (a mimic
    joint) — it is NOT listed below; MuJoCo solves it. Only the 16 driven joints
    (thumb has j1..j4; index/middle/ring/little have j1..j3) are commanded.
  * Contact params for a longer hold live in ``nailong_cfg.py``
    (``_NAILONG_FRICTION`` / ``_SOLREF`` / ``_SOLIMP`` / ``priority=1``).

The hand-shaped seed itself was hand-tuned in ``pose_editor.py`` (holds the
object ~10 s before it slides — a good, disturbable start). Downstream training
adds init noise + disturbance around this pose; recommended ranges are printed
by ``calibrate_grasp.py`` and refined there.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg

# ---------------------------------------------------------------------------
# Hand root pose — rotated R_y(-60°) about world Y so the palm faces the object
# ---------------------------------------------------------------------------
NAILONG_HAND_Y_DEG = -60.0
NAILONG_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
# Quaternion (wxyz) for R_y(-60°): (cos(-30°), 0, sin(-30°), 0).
NAILONG_ROBOT_ROOT_ROT = (
  math.cos(math.radians(NAILONG_HAND_Y_DEG) / 2.0),
  0.0,
  math.sin(math.radians(NAILONG_HAND_Y_DEG) / 2.0),
  0.0,
)  # ≈ (0.866025, 0.0, -0.5, 0.0)

# ---------------------------------------------------------------------------
# Hand joint angles — the 16 DRIVEN joints (regex-keyed, mjlab convention)
# ---------------------------------------------------------------------------
# NOTE: ``.*_(index|middle|ring|little)_joint_4`` is a mimic (equality) joint and
# is intentionally absent — do not command it. Values below are the tuned grasp.
NAILONG_GRASP_JOINT_POS: dict[str, float] = {
  # Thumb — 4 independent joints (j4 is a real actuator)
  ".*_thumb_joint_1": 0.2409,
  ".*_thumb_joint_2": 0.0349,
  ".*_thumb_joint_3": 0.4241,
  ".*_thumb_joint_4": 0.7500,
  # Index — j4 mimic of j3 (omitted)
  ".*_index_joint_1": -0.1640,
  ".*_index_joint_2": 1.2985,
  ".*_index_joint_3": 0.6423,
  # Middle
  ".*_middle_joint_1": 0.1604,
  ".*_middle_joint_2": 1.2758,
  ".*_middle_joint_3": 0.6702,
  # Ring (support)
  ".*_ring_joint_1": 0.0585,
  ".*_ring_joint_2": 1.0279,
  ".*_ring_joint_3": 1.0270,
  # Little (support)
  ".*_little_joint_1": 0.0137,
  ".*_little_joint_2": 1.0273,
  ".*_little_joint_3": 1.0270,
}

NAILONG_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_ROBOT_ROOT_POS,
  rot=NAILONG_ROBOT_ROOT_ROT,
  joint_pos=NAILONG_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# ---------------------------------------------------------------------------
# Nailong initial pose — upright (竖直), above the fingertip cage
# ---------------------------------------------------------------------------
# World pose in the calibrate scene (hand root at NAILONG_ROBOT_ROOT_POS). The
# offset from the hand root is (-0.0497, +0.0247, +0.1359) m.
NAILONG_OBJECT_INIT_POS = (-0.0497, 0.0247, 0.6359)
NAILONG_OBJECT_INIT_ROT = (1.0, 0.0, 0.0, 0.0)  # identity == upright/竖直

NAILONG_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_OBJECT_INIT_POS,
  rot=NAILONG_OBJECT_INIT_ROT,
)

# Convenience dict mirroring the pose_editor "seed" print format, for tools that
# want the raw 16-joint mapping (no regex) + object pose in one object.
NAILONG_GRASP_SEED = {
  "hand_y_deg": NAILONG_HAND_Y_DEG,
  "joint_pos": {
    "right_thumb_joint_1": 0.2409,
    "right_thumb_joint_2": 0.0349,
    "right_thumb_joint_3": 0.4241,
    "right_thumb_joint_4": 0.7500,
    "right_index_joint_1": -0.1640,
    "right_index_joint_2": 1.2985,
    "right_index_joint_3": 0.6423,
    "right_middle_joint_1": 0.1604,
    "right_middle_joint_2": 1.2758,
    "right_middle_joint_3": 0.6702,
    "right_ring_joint_1": 0.0585,
    "right_ring_joint_2": 1.0279,
    "right_ring_joint_3": 1.0270,
    "right_little_joint_1": 0.0137,
    "right_little_joint_2": 1.0273,
    "right_little_joint_3": 1.0270,
  },
  "object_pos": NAILONG_OBJECT_INIT_POS,
  "object_quat": NAILONG_OBJECT_INIT_ROT,
}


# ---------------------------------------------------------------------------
# Four-finger enclosing grasp (v2) — tuned for SPINNING, not static holding
# ---------------------------------------------------------------------------
# The original seed above is a three-finger fingertip pinch, calibrated to hold
# the object still. Measured, that geometry caps in-hand rotation at ~41 deg
# regardless of gait amplitude (1.0 and 0.1 both stall there): the fingertips
# simply run out of travel, and across 1024 random gaits x 5 wrist angles the
# object was NEVER retained for 120 steps. Rotation needs the object enclosed
# so a finger can leave and rejoin without the remaining fingers squeezing it
# out.
#
# This v2 seed adds the ring finger to the working set (measured on the trained
# 3-finger policy: ring contacted 2 times in 400 steps, little 0 — two fingers
# were idle) and seats the object ~13 mm deeper into the hand.
#
# IMPORTANT: these values are read from ``pose_editor`` BEFORE enabling physics.
# An earlier capture taken after settling had the object tilted 52.6 deg, which
# silently redefined the task -- the spin axis is derived from the object's own
# +Z at the default pose, so a tilted default tilts the target axis 50 deg off
# vertical. With ``rot`` = identity here the axis stays world-up, matching the
# task's stated goal of spinning about +Z.
NAILONG_V2_HAND_Y_DEG = -60.0

NAILONG_V2_GRASP_JOINT_POS: dict[str, float] = {
  # Thumb — 4 independent joints
  ".*_thumb_joint_1": 0.2411,
  ".*_thumb_joint_2": -0.1484,
  ".*_thumb_joint_3": 0.2823,
  ".*_thumb_joint_4": 0.7498,
  # Index — j4 is an equality polynomial of j3 (not commanded)
  ".*_index_joint_1": -0.4049,
  ".*_index_joint_2": 1.4800,
  ".*_index_joint_3": 0.6911,
  # Middle
  ".*_middle_joint_1": -0.0262,
  ".*_middle_joint_2": 1.3334,
  ".*_middle_joint_3": 0.6701,
  # Ring — now an active participant, not just support
  ".*_ring_joint_1": 0.5436,
  ".*_ring_joint_2": 1.4172,
  ".*_ring_joint_3": 0.9078,
  # Little
  ".*_little_joint_1": 0.4922,
  ".*_little_joint_2": 1.0273,
  ".*_little_joint_3": 1.0271,
}

NAILONG_V2_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_ROBOT_ROOT_POS,
  rot=NAILONG_ROBOT_ROOT_ROT,  # R_y(-60 deg), same wrist as v1
  joint_pos=NAILONG_V2_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# Identity rotation: object +Z == world +Z, so the derived spin axis is world-up.
NAILONG_V2_OBJECT_INIT_POS = (-0.0397, 0.0147, 0.6309)
NAILONG_V2_OBJECT_INIT_ROT = (1.0, 0.0, 0.0, 0.0)

NAILONG_V2_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_V2_OBJECT_INIT_POS,
  rot=NAILONG_V2_OBJECT_INIT_ROT,
)


# ---------------------------------------------------------------------------
# Five-finger grasp on a DOUBLE-SIZE nailong (v3) — hand-tuned in pose_editor
# ---------------------------------------------------------------------------
# The reason for a bigger object is measured, not aesthetic. On the authored-size
# nailong no finger can leave the grasp: retracting any one of thumb / index /
# middle drops the object within 0.16 s, and ring / little turn out to carry no
# load at all (retracting them changes the 4.01 s passive hold by nothing). So
# there is no finger free to release, reposition and re-engage — which is exactly
# the cycle a sustained spinning gait needs, and its absence is why the trained
# policy delivers one opening stroke and then decays (last/peak = 0.09).
#
# At 2x linear size the same sweep finds a genuine driver: with the MIDDLE finger
# retracted, the remaining fingers hold for the full 10 s test window and keep 3
# fingertips in contact. A larger object simply gives more fingers somewhere to
# push against.
#
# Mass is deliberately NOT scaled with size. Geometric scaling would make a 2x
# object 8x heavier (240 g), which changes the problem far more than the size
# does; keeping mass independent isolates the effect being tested.
NAILONG_V3_SIZE_SCALE = 2.0

NAILONG_V3_GRASP_JOINT_POS: dict[str, float] = {
  # Thumb
  ".*_thumb_joint_1": 0.2428,
  ".*_thumb_joint_2": -0.3651,
  ".*_thumb_joint_3": 0.1109,
  ".*_thumb_joint_4": 0.7489,
  # Index — j4 is an equality polynomial of j3 (not commanded)
  ".*_index_joint_1": -0.6143,
  ".*_index_joint_2": 1.4382,
  ".*_index_joint_3": 0.9148,
  # Middle — the intended free DRIVER finger (measured: it can leave)
  ".*_middle_joint_1": -0.1886,
  ".*_middle_joint_2": 1.2757,
  ".*_middle_joint_3": 0.6698,
  # Ring
  ".*_ring_joint_1": 0.0587,
  ".*_ring_joint_2": 1.0278,
  ".*_ring_joint_3": 1.0395,
  # Little
  ".*_little_joint_1": 0.6388,
  ".*_little_joint_2": 1.3684,
  ".*_little_joint_3": 1.0274,
}

NAILONG_V3_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_ROBOT_ROOT_POS,
  rot=NAILONG_ROBOT_ROOT_ROT,  # R_y(-60 deg), same wrist as v1/v2
  joint_pos=NAILONG_V3_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# NOT identity, unlike v2: the object is tilted in the grasp, so the spin axis
# (+Z in the object's own frame) is no longer world-up. Resolved into the palm
# frame it is (+0.95590, +0.17407, +0.23656) — the trainer derives this itself
# from these two poses, so the value is recorded here only as a cross-check.
NAILONG_V3_OBJECT_INIT_POS = (-0.0397, -0.0003, 0.6359)
NAILONG_V3_OBJECT_INIT_ROT = (0.9864, -0.0899, 0.1374, -0.0116)

NAILONG_V3_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_V3_OBJECT_INIT_POS,
  rot=NAILONG_V3_OBJECT_INIT_ROT,
)


# ---------------------------------------------------------------------------
# Five-finger grasp on a 2.15x nailong (v4) — hand-tuned in pose_editor
# ---------------------------------------------------------------------------
# Refinement of v3: size 2.0 -> 2.15, fingers re-closed to suit, object dropped
# 5 mm (z 0.6359 -> 0.6309). Object orientation and wrist are unchanged from v3.
# At 2.15x the collision hull is ~4.5 x 6.2 x 7.8 cm.
#
# Same rationale as v3 for why the object is oversized at all: on the authored
# size no finger can leave the grasp without the object falling within 0.16 s, so
# there is no finger free to release-reposition-reengage, which is the cycle a
# sustained spinning gait needs.
NAILONG_V4_SIZE_SCALE = 2.15

NAILONG_V4_GRASP_JOINT_POS: dict[str, float] = {
  # Thumb
  ".*_thumb_joint_1": 0.2469,
  ".*_thumb_joint_2": -0.3501,
  ".*_thumb_joint_3": 0.0816,
  ".*_thumb_joint_4": 0.7471,
  # Index — j4 is an equality polynomial of j3 (not commanded)
  ".*_index_joint_1": -0.6140,
  ".*_index_joint_2": 1.3819,
  ".*_index_joint_3": 0.9122,
  # Middle
  ".*_middle_joint_1": -0.1889,
  ".*_middle_joint_2": 1.1869,
  ".*_middle_joint_3": 0.6704,
  # Ring
  ".*_ring_joint_1": 0.0588,
  ".*_ring_joint_2": 0.9426,
  ".*_ring_joint_3": 0.9995,
  # Little
  ".*_little_joint_1": 0.6379,
  ".*_little_joint_2": 1.3684,
  ".*_little_joint_3": 1.0271,
}

NAILONG_V4_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_ROBOT_ROOT_POS,
  rot=NAILONG_ROBOT_ROOT_ROT,  # R_y(-60 deg), unchanged since v1
  joint_pos=NAILONG_V4_GRASP_JOINT_POS,
  joint_vel={".*": 0.0},
)

# Tilted in the grasp, so the spin axis (+Z in the object frame) is not world-up.
# In the palm frame it resolves to (+0.95589, +0.17415, +0.23651); the trainer
# derives that itself from these two poses, recorded here only as a cross-check.
NAILONG_V4_OBJECT_INIT_POS = (-0.0397, -0.0003, 0.6309)
NAILONG_V4_OBJECT_INIT_ROT = (0.9864, -0.0899, 0.1374, -0.0116)

NAILONG_V4_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=NAILONG_V4_OBJECT_INIT_POS,
  rot=NAILONG_V4_OBJECT_INIT_ROT,
)

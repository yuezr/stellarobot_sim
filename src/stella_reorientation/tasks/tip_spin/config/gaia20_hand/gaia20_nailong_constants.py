# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 + nailong constants for the tip-spin task.

The initial states come straight from
``assets/objects/inhand_object/nailong_grasp_constants.py`` (the human-tuned,
verified START grasp: hand ``R_y(-60deg)``, 16 driven joint angles, nailong upright).
They are re-exported rather than redefined so there stays exactly one source of
truth.

The geometry-pattern tuples are copied from
``reorient/config/gaia20_hand/env_cfgs.py`` because that module declares them
``_``-private; duplicating a handful of regexes is preferable to reaching into a
neighbouring task's privates or modifying it.
"""

from __future__ import annotations

from stella_reorientation.assets.objects.inhand_object.nailong_grasp_constants import (
  NAILONG_OBJECT_INIT_STATE,
  NAILONG_ROBOT_INIT_STATE,
)

__all__ = [
  "GAIA20_ACTUATED_JOINT_NAMES",
  "GAIA20_CAGE_ESCAPE_BODIES",
  "GAIA20_CONTACT_PARAMS_FINGER_GEOMS",
  "GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS",
  "GAIA20_DISTAL_OBJECT_CONTACT_BODIES",
  "GAIA20_FINGER_COLLISION_GEOMS",
  "GAIA20_PALM_BODY_NAMES",
  "GAIA20_PALM_SUBTREE_BODY",
  "GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES",
  "GAIA20_RESET_JOINT_POSITION_RANGE",
  "GAIA20_ROBOT_CONTACT_GEOMS",
  "GAIA20_TIP_BODY_NAMES",
  "GAIA20_TIP_COLLISION_GEOMS",
  "GAIA20_TIP_SITE_NAMES",
  "NAILONG_OBJECT_INIT_STATE",
  "NAILONG_ROBOT_INIT_STATE",
]

_FINGERS = r"(thumb|index|middle|ring|little)"
_NON_THUMB = r"(index|middle|ring|little)"

# The 16 DRIVEN joints. Thumb has j1..j4; the other fingers' joint_4 is an MJCF
# equality polynomial of joint_3 -- not actuated, and not readable on hardware.
# Restricting the policy's joint-angle observation to these makes the obs match
# what a real encoder can supply.
GAIA20_ACTUATED_JOINT_NAMES = (
  r".*_thumb_joint_[1-4]",
  rf".*_{_NON_THUMB}_joint_[1-3]",
)

GAIA20_TIP_SITE_NAMES = (rf".*_{_FINGERS}_tip",)
GAIA20_TIP_BODY_NAMES = (rf".*_{_FINGERS}_link_4",)
GAIA20_TIP_COLLISION_GEOMS = (rf".*_{_FINGERS}_link_4_col",)
GAIA20_PALM_BODY_NAMES = (".*_palm_link",)
GAIA20_PALM_SUBTREE_BODY = "right_palm_link"
GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES = (
  ".*_palm_link",
  rf".*_{_FINGERS}_link_[12]",
)
GAIA20_DISTAL_OBJECT_CONTACT_BODIES = (rf".*_{_FINGERS}_link_[34]",)
GAIA20_FINGER_COLLISION_GEOMS = (rf".*_{_FINGERS}_link_[1-4]_col",)
GAIA20_ROBOT_CONTACT_GEOMS = (
  "right_base_link_col",
  rf".*_{_FINGERS}_link_[1-4]_col",
)
GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS = (
  "right_base_link_col",
  "right_thumb_link_1_col",
  "right_thumb_link_3_col",
  "right_thumb_link_4_col",
)
GAIA20_CONTACT_PARAMS_FINGER_GEOMS = (rf".*_{_NON_THUMB}_link_[2-4]_col",)
GAIA20_CAGE_ESCAPE_BODIES = (
  ".*_palm_link",
  rf".*_{_FINGERS}_link_[1-4]",
)

# Tight jitter around the calibrated grasp. Reorient uses (-0.3, -0.1) to open the
# hand on reset; this task must START from a working grasp, so the noise only has
# to make the policy robust, not re-establish the grip.
#
# 0.02, not the 0.05 that calibrate_grasp's robustness probe reports as the safe
# band. MEASURED under zero action, which isolates the grasp from the policy:
#   jitter 0.05 + 5 mm  -> median 41 steps to cage_drop
#   jitter 0.02 + 2 mm  -> median 50 steps
#   no reset noise      -> median 51 steps
# So the reset noise alone was costing ~10 steps (~24 %) of grasp lifetime, and
# 0.02 recovers almost all of it while keeping the randomization. This mattered
# because survival sat at 28.4 +/- 0.7 across six reward/curriculum configurations
# (a 4.6 % spread against spin rate's 25 %) -- it is bounded by the grasp, not the
# reward, and 77 % of episodes end in cage_drop rather than timeout.
GAIA20_RESET_JOINT_POSITION_RANGE = {
  ".*_joint_1": (-0.02, 0.02),
  ".*_joint_2": (-0.02, 0.02),
  ".*_joint_3": (-0.02, 0.02),
  ".*_joint_4": (-0.02, 0.02),
}

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaiapro joint-ordering constants + the 21-joint action set.

Single source of truth for the 21/21 joint-name tuples, shared by the grasp
tooling (``scripts/tools/{calibrate_grasp,pose_editor}.py``) and any in-package
reader that has to bind an ``.npy`` grasp back onto the model. Parallel to the
Gaia20 tuples inlined in ``calibrate_grasp.py``; nothing here modifies Gaia20.

Joint facts (verified against ``gaiapro_right.xml``):

  * 21 sim joints, ``right_<finger>_joint_<n>``: the thumb has FIVE (1..5), each
    of the other four fingers four (1..4).
  * All 21 are DRIVEN (a position actuator per joint). Gaia20 drives only 16 and
    leaves its non-thumb ``joint_4`` as a passive equality/tendon mimic; Gaiapro
    has no such mimic, so there is no ``fill_passive_joints`` helper here and the
    action set == the full sim joint set (identity index mapping).
"""

from __future__ import annotations

import numpy as np

_FINGERS = ("thumb", "index", "middle", "ring", "little")

# 21 sim joints in address order (thumb j1..j5, then index/middle/ring/little j1..j4).
GAIA_PRO_SIM_JOINT_NAMES_21 = tuple(
  f"right_{finger}_joint_{n}"
  for finger in _FINGERS
  for n in ((1, 2, 3, 4, 5) if finger == "thumb" else (1, 2, 3, 4))
)

# All 21 driven; order matches the actuator order in gaiapro_right.xml.
GAIA_PRO_ACTION_JOINT_NAMES_21 = GAIA_PRO_SIM_JOINT_NAMES_21

# Identity index mapping: each action joint sits at its own index in the 21-name order.
GAIA_PRO_ACTION_IDX_IN_21 = np.arange(21, dtype=np.int64)

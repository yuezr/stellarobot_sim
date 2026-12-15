# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Fixed GaiaPro grasp-search scene, independent of any collected grasp cache.

The lightning_grasp route (``import_lightning_grasps`` -> ``validate_lightning_*``
-> the 32-column cache) needs one thing from the robot: the world transform of the
hand base it should express imported object poses in. That transform must not come
from a *tuned grasp* -- the pose-reach reset state
(``gaiapro_constants.GAIAPRO_POSE_REACH_ROBOT_INIT_STATE``) is resolved from
``cache/hammer_initial_state_gaiapro.npy``, so importing it here would make the
search scene depend on the very artifact it is supposed to produce, and a re-tune
would silently move the frame every previously imported candidate was expressed in.

The pose is therefore built from the asset's own home keyframe. Its numbers happen
to equal the tuned state's root pos/rot today (``(0, 0, 0.5)`` and ``R_y(-90)``);
the point is that they are the same *by construction of the asset*, not by
coincidence of a cache row.
"""

from mjlab.entity import EntityCfg
from stella_reorientation.assets.robots.Gaiapro_Right.gaiapro_right_cfg import (
  GAIAPRO_HAND_HOME_KEYFRAME,
)

# Match the pose-reach palm-up wrist convention. The joint posture is the robot
# asset's home keyframe, not a tuned grasp or a cache row.
GAIA_PRO_GRASP_ROBOT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.5),
  rot=(0.7071067811865476, 0.0, -0.7071067811865475, 0.0),
  # ``dict(...)``: the keyframe's mapping is a shared regex table, and two
  # EntityCfgs holding the same object would let one scene's edit reach the other.
  joint_pos=dict(GAIAPRO_HAND_HOME_KEYFRAME.joint_pos),
  joint_vel={".*": 0.0},
)

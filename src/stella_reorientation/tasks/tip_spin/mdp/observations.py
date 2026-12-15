# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Observation terms for the tip-spin task — **critic only**.

The policy is intentionally blind: its observation is pure proprioception
(joint angles, joint-target error, action history), all reused unchanged from
``reorient.mdp``. Nothing in this module is on the policy path.

Everything here is privileged information for the value function, which only runs
during training. Palm-frame poses are exact in simulation and involve no AprilTag
or wrist-marker calibration, so the ``TAG_IN_PALM`` constants (authored against
the older gaia16 hand, and documented as imprecise in ``deploy/reorient/lib``)
are deliberately not used anywhere in this task.
"""

from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, quat_mul

from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state
from stella_reorientation.utils.curriculum import get_curriculum_value

_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_DEFAULT_PALM_CFG = SceneEntityCfg("robot", body_names=(".*_palm_link",))


def _palm_pose(env, robot_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
  robot = env.scene[robot_cfg.name]
  body_ids = robot_cfg.body_ids
  if isinstance(body_ids, slice):
    resolved, _ = robot.find_bodies(robot_cfg.body_names)
    palm_id = int(resolved[0])
  else:
    palm_id = int(body_ids[0])
  pose = robot.data.body_link_pose_w[:, palm_id, :]
  return pose[:, :3], pose[:, 3:7]


def object_pos_in_palm(
  env,
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
) -> torch.Tensor:
  """Object position in the palm frame, ``(N, 3)``.

  Palm-frame rather than world-frame so it is invariant to the wrist pitch
  randomization, matching the frame the spin axis is defined in.
  """
  obj = env.scene[object_cfg.name]
  palm_pos, palm_quat = _palm_pose(env, robot_cfg)
  return quat_apply_inverse(palm_quat, obj.data.root_link_pos_w - palm_pos)


def object_rot_6d_in_palm(
  env,
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
) -> torch.Tensor:
  """Object orientation in the palm frame as a 6D rotation, ``(N, 6)``.

  6D (last two rows of the rotation matrix) rather than a quaternion: continuous,
  no double-cover sign ambiguity, and better behaved as a network input. Matches
  the convention of reorient's ``palm_rot_6d_w``.
  """
  obj = env.scene[object_cfg.name]
  _, palm_quat = _palm_pose(env, robot_cfg)
  quat_in_palm = quat_mul(
    torch.cat([palm_quat[:, :1], -palm_quat[:, 1:]], dim=-1),
    obj.data.root_link_quat_w,
  )
  rot = matrix_from_quat(quat_in_palm)
  return rot.reshape(*rot.shape[:-2], 9)[..., 3:]


def spin_progress(
  env,
  curriculum_term: str = "spin_speed",
  default_target_speed: float = 0.5,
) -> torch.Tensor:
  """Spin task progress, ``(N, 3)`` = ``[spin/target, target, cos_tilt]``.

  Gives the critic the same quantities the reward is built from, so it does not
  have to re-infer them from raw state. ``target`` is included because it moves
  with the curriculum: without it the critic cannot explain why an identical
  physical spin rate earns a different reward at different training stages.
  """
  state = get_tip_spin_state(env)
  target = max(
    float(get_curriculum_value(env, curriculum_term, default_target_speed)), 1e-3
  )
  target_col = torch.full_like(state.spin_rate, target)
  return torch.stack(
    [state.spin_rate / target, target_col, state.cos_tilt], dim=-1
  )


def tip_contact_summary(
  env,
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("tip_object_contact"),
) -> torch.Tensor:
  """Number of fingertip slots reporting contact with the object, ``(N, 1)``.

  The sensor is configured ``reduce="mindist", num_slots=1``, so this is 0 or 1
  rather than a per-finger count. Kept that way on purpose: switching to
  ``reduce="none", num_slots=5`` changes the sensor's shape, which
  ``tip_slide_penalty`` silently truncates against.
  """
  sensor: ContactSensor = env.scene[sensor_cfg.name]
  if sensor.data.found is None:
    return torch.zeros((env.num_envs, 1), device=env.device)
  return (sensor.data.found > 0).float().sum(dim=-1, keepdim=True)

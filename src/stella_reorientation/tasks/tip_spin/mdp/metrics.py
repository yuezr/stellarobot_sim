# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Spin-specific metrics.

All metrics are averaged over ``step_count`` by mjlab's MetricsManager (there is
no per-term ``reduce``), so read these as episode means rather than final values.
"""

from __future__ import annotations

import math

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state


def spin_rate_rad_s(env) -> torch.Tensor:
  """Measured angular rate about the target axis, rad/s.

  The single most important training curve: it is the task objective in physical
  units, unlike ``Episode_Reward/spin_rate`` which is normalized by the moving
  curriculum target.
  """
  return get_tip_spin_state(env).spin_rate


def spin_rate_abs(env) -> torch.Tensor:
  """Unsigned spin rate — separates "spinning the wrong way" from "not spinning".

  If ``spin_rate_rad_s`` sits near zero while this is large, the policy is
  oscillating rather than failing to move the object.
  """
  return get_tip_spin_state(env).spin_rate.abs()


def total_revolutions(env) -> torch.Tensor:
  """Signed accumulated revolutions about the target axis this episode."""
  return get_tip_spin_state(env).total_revolutions


def object_tilt_deg(env) -> torch.Tensor:
  """Angle between the spun marker and the target spin axis, degrees.

  The marker is the object-body axis aligned with the commanded axis at reset
  (the object's own axis under ``axis_frame="object"``, the palm-aligned marker
  under ``axis_frame="palm"``). The real failure mode for this task (total
  rotation is NOT a failure — rotation about the commanded axis is exactly what
  is being rewarded).
  """
  state = get_tip_spin_state(env)
  return torch.acos(state.cos_tilt) * (180.0 / math.pi)


def object_z_palm_x_tilt_deg(
  env,
  object_cfg: SceneEntityCfg,
  robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Angle between the object's +Z body axis and the palm's +X axis, degrees.

  The physical quantity behind ``object_z_palm_x_alignment``: 0 deg means the
  ball's +Z points along the palm's +X (the commanded holding orientation for the
  "spin about own +Z, that +Z parallel to palm +X" strategy), 90 deg means it is
  rolled to face the palm normal or a finger, 180 deg is anti-parallel (flipped).
  Gravity-invariant under wrist DR -- both axes are palm/body-frame fixed.
  """
  obj = env.scene[object_cfg.name]
  robot = env.scene[robot_cfg.name]
  obj_quat = obj.data.root_link_quat_w
  palm_quat = robot.data.body_link_pose_w[:, robot_cfg.body_ids[0], 3:7]

  obj_z = torch.zeros_like(obj_quat[..., :3])
  obj_z[..., 2] = 1.0
  obj_z_w = quat_apply(obj_quat, obj_z)

  palm_x = torch.zeros_like(palm_quat[..., :3])
  palm_x[..., 0] = 1.0
  palm_x_w = quat_apply(palm_quat, palm_x)

  cos = (obj_z_w * palm_x_w).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
  return torch.acos(cos) * (180.0 / math.pi)

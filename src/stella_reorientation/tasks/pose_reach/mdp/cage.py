# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse

from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  read_active_root_pos_w,
)

if TYPE_CHECKING:
  from mjlab.viewer.debug_visualizer import DebugVisualizer


_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_CAGE_COUNTER_ATTR = "_cage_penalty_counter"
_CAGE_Z_UPPER_MARGIN = 0.03

CAGE_DROP_MAX_OUTSIDE_STEPS = 10
"""Consecutive outside-the-cage steps after which the object counts as dropped.

Shared rather than repeated because two configs and one reward term all have to
agree on it, and they are edited in different files:

  * ``cage_drop`` (the termination) -- ``counter >= CAGE_DROP_MAX_OUTSIDE_STEPS``;
  * ``CageEscapePenalty`` (the reward) -- ``counter >= CAGE_DROP_MAX_OUTSIDE_STEPS``
    is the flat drop indicator Eq. (10)'s ``d_t`` is paid on;
  * ``goal_completion_reward`` -- Eq. (7)'s ``s_t`` requires the object to be
    *retained*, which is exactly the complement of this predicate.

They must be one number. ``s_t`` and the termination disagreeing would mean the
step before a drop is rewarded as a hold, which is a reward for the last instant
of losing the object; and ``d_t`` disagreeing with the termination would put the
penalty and the episode end on different events.
"""


def _compute_cage_bounds_in_palm(
  hand_in_palm: torch.Tensor,
  margin: float,
  z_upper_margin: float = _CAGE_Z_UPPER_MARGIN,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  xy_min = hand_in_palm[:, :, :2].min(dim=1).values - margin
  xy_max = hand_in_palm[:, :, :2].max(dim=1).values + margin
  z_min = hand_in_palm[:, :, 2].min(dim=1).values - margin
  z_max = hand_in_palm[:, :, 2].max(dim=1).values + z_upper_margin
  return xy_min, xy_max, z_min, z_max


def _compute_cage_aabb_escape_in_palm(
  cube_in_palm: torch.Tensor,
  hand_in_palm: torch.Tensor,
  margin: float,
  z_upper_margin: float = _CAGE_Z_UPPER_MARGIN,
) -> torch.Tensor:
  """Pure-tensor AABB escape distance in palm frame."""
  xy_min, xy_max, z_min, z_max = _compute_cage_bounds_in_palm(
    hand_in_palm, margin=margin, z_upper_margin=z_upper_margin
  )

  cx, cy, cz = cube_in_palm[:, 0], cube_in_palm[:, 1], cube_in_palm[:, 2]
  dx = torch.relu(xy_min[:, 0] - cx) + torch.relu(cx - xy_max[:, 0])
  dy = torch.relu(xy_min[:, 1] - cy) + torch.relu(cy - xy_max[:, 1])
  dz = torch.relu(z_min - cz) + torch.relu(cz - z_max)
  return dx + dy + dz


def _compute_cage_escape_dist(
  env,
  robot_cfg: SceneEntityCfg,
  margin: float,
) -> torch.Tensor:
  """Compute how far the held object has escaped the hand AABB cage in palm frame."""
  obj_pos_w = read_active_root_pos_w(env)
  robot: Entity = env.scene[robot_cfg.name]

  palm_id = robot_cfg.body_ids[0]
  palm_pos = robot.data.body_link_pose_w[:, palm_id, :3]
  palm_quat = robot.data.body_link_pose_w[:, palm_id, 3:7]

  hand_ids = robot_cfg.body_ids
  hand_pos_w = robot.data.body_link_pose_w[:, hand_ids, :3]
  hand_rel = hand_pos_w - palm_pos.unsqueeze(1)
  palm_quat_b = palm_quat.unsqueeze(1).expand(-1, hand_rel.shape[1], -1)
  hand_in_palm = quat_apply_inverse(palm_quat_b, hand_rel)

  cube_rel = obj_pos_w - palm_pos
  cube_in_palm = quat_apply_inverse(palm_quat, cube_rel)

  return _compute_cage_aabb_escape_in_palm(
    cube_in_palm, hand_in_palm, margin=margin, z_upper_margin=_CAGE_Z_UPPER_MARGIN
  )


_CAGE_RGBA_INSIDE = (0.2, 0.9, 0.2, 0.25)
_CAGE_RGBA_OUTSIDE = (0.95, 0.2, 0.2, 0.25)


def update_cage_penalty_counter(
  counter: torch.Tensor,
  outside: torch.Tensor,
  decay_rate: float = 0.5,
  max_count: float = 15.0,
) -> torch.Tensor:
  """Update soft penalty counter: +1 outside, gradual decay inside."""
  result = torch.where(outside, counter + 1, (counter - decay_rate).clamp(min=0))
  return result.clamp(max=max_count)


def drop_indicator(
  prev_counter: torch.Tensor,
  max_outside_steps: int = CAGE_DROP_MAX_OUTSIDE_STEPS,
) -> torch.Tensor:
  """POISE Eq. (10)'s ``d_t``: 1 on the step the object counts as dropped.

  A flat indicator, not a ramp. What it replaces was ``outside * counter /
  max_outside_steps * drop_scale`` -- a penalty that grew the longer the object
  stayed out, charged at weight -300. Eq. (10) charges a flat ``-80 * d_t``, and
  the difference is not cosmetic: the ramp is a penalty on *duration*, so it
  competes with the episode's own length, while the indicator prices the event
  once.

  **It reads the counter from before this step's update, deliberately.** The
  manager computes terminations before rewards (``manager_based_rl_env.py:429``
  vs ``:433``), and the counter is only advanced inside this reward term -- so
  ``cage_drop`` at step *t* sees the value this term published at *t-1*. Reading
  the same pre-update value here is what makes ``d_t`` and the termination
  literally the same boolean on the same step:

  ============  =======================  =================  ==============
  step          counter after update     ``cage_drop``      ``d_t``
  ============  =======================  =================  ==============
  *t*           reaches 10               reads 9 -> no      reads 9 -> 0
  *t+1*         stays 10                 reads 10 -> fires  reads 10 -> 1
  *t+2*         reset to 0 by the reset  reads 0 -> no      reads 0 -> 0
  ============  =======================  =================  ==============

  Reading the *post*-update counter instead is the obvious-looking mistake: it
  fires at *t* and again at *t+1*, so a single drop costs 160 rather than 80 --
  and the penalty would land one step *before* the episode ends rather than on
  it, which is what the shared constant's docstring forbids.
  """
  return (prev_counter >= max(int(max_outside_steps), 1)).float()


def read_cage_penalty_counter(env):
  return getattr(env, _CAGE_COUNTER_ATTR, None)


class CageEscapePenalty(ManagerTermBase):
  """Reward term that pays Eq. (10)'s ``-80 * d_t`` for a dropped object.

  Named for what it still does -- the escape test, the counter and the debug
  overlay are all here -- rather than for what it used to return; the payment
  itself is now a flat indicator (see :func:`drop_indicator`).

  The counter is *also* the shared state behind two other terms, which is why
  this term cannot be deleted even if its own payment were dropped:
  ``cage_drop`` terminates on it and Eq. (7)'s ``s_t`` requires the complement
  of it. Hence the weight check below.
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    if cfg.weight == 0.0:
      raise ValueError(
        "CageEscapePenalty weight must not be 0: cage_drop termination "
        "depends on the counter updated by this reward term."
      )
    params = cfg.params
    self._robot_cfg: SceneEntityCfg = params.get("robot_cfg", _DEFAULT_ROBOT_CFG)
    self._margin: float = params.get("margin", 0.01)
    self._max_outside_steps: int = params.get(
      "max_outside_steps", CAGE_DROP_MAX_OUTSIDE_STEPS
    )
    self._counter_decay_rate: float = params.get("counter_decay_rate", 0.5)
    self._penalty_counter = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids) -> None:
    self._penalty_counter[env_ids] = 0
    setattr(self._env, _CAGE_COUNTER_ATTR, self._penalty_counter)

  def __call__(
    self,
    env,
    robot_cfg: SceneEntityCfg | None = None,
    margin: float | None = None,
    max_outside_steps: int | None = None,
  ) -> torch.Tensor:
    robot_cfg = self._robot_cfg if robot_cfg is None else robot_cfg
    margin = self._margin if margin is None else margin
    max_outside_steps = (
      self._max_outside_steps if max_outside_steps is None else max_outside_steps
    )

    escape_dist = _compute_cage_escape_dist(env, robot_cfg, margin)
    outside = escape_dist > 0

    prev_counter = self._penalty_counter
    self._penalty_counter = update_cage_penalty_counter(
      prev_counter, outside, self._counter_decay_rate
    )
    setattr(env, _CAGE_COUNTER_ATTR, self._penalty_counter)

    # ``prev_counter``, not the updated one: see ``drop_indicator``.
    return drop_indicator(prev_counter, max_outside_steps)

  def debug_vis(self, visualizer: "DebugVisualizer") -> None:
    if not hasattr(visualizer, "mj_model") or not hasattr(visualizer, "scn"):
      return
    import mujoco

    env = self._env
    obj_pos_w = read_active_root_pos_w(env)
    robot: Entity = env.scene[self._robot_cfg.name]

    palm_id = self._robot_cfg.body_ids[0]
    palm_pos = robot.data.body_link_pose_w[:, palm_id, :3]
    palm_quat = robot.data.body_link_pose_w[:, palm_id, 3:7]

    hand_ids = self._robot_cfg.body_ids
    hand_pos_w = robot.data.body_link_pose_w[:, hand_ids, :3]
    hand_rel = hand_pos_w - palm_pos.unsqueeze(1)
    palm_quat_b = palm_quat.unsqueeze(1).expand(-1, hand_rel.shape[1], -1)
    hand_in_palm = quat_apply_inverse(palm_quat_b, hand_rel)

    cube_rel = obj_pos_w - palm_pos
    cube_in_palm = quat_apply_inverse(palm_quat, cube_rel)

    xy_min, xy_max, z_min, z_max = _compute_cage_bounds_in_palm(
      hand_in_palm, margin=self._margin, z_upper_margin=_CAGE_Z_UPPER_MARGIN
    )
    escape = _compute_cage_aabb_escape_in_palm(
      cube_in_palm,
      hand_in_palm,
      margin=self._margin,
      z_upper_margin=_CAGE_Z_UPPER_MARGIN,
    )

    palm_rot = matrix_from_quat(palm_quat)

    mj_scene = visualizer.scn
    for env_idx in range(env.num_envs):
      if mj_scene.ngeom >= mj_scene.maxgeom:
        break
      xmin = xy_min[env_idx, 0].item()
      xmax = xy_max[env_idx, 0].item()
      ymin = xy_min[env_idx, 1].item()
      ymax = xy_max[env_idx, 1].item()
      zmin = z_min[env_idx].item()
      zmax = z_max[env_idx].item()

      center_palm = np.array(
        [
          0.5 * (xmin + xmax),
          0.5 * (ymin + ymax),
          0.5 * (zmin + zmax),
        ],
        dtype=np.float64,
      )
      half_size = np.array(
        [
          0.5 * (xmax - xmin),
          0.5 * (ymax - ymin),
          0.5 * (zmax - zmin),
        ],
        dtype=np.float64,
      )

      rot = palm_rot[env_idx].detach().cpu().numpy().astype(np.float64)
      palm_pos_np = palm_pos[env_idx].detach().cpu().numpy().astype(np.float64)
      center_world = palm_pos_np + rot @ center_palm

      rgba = np.array(
        _CAGE_RGBA_OUTSIDE if escape[env_idx].item() > 0 else _CAGE_RGBA_INSIDE,
        dtype=np.float32,
      )

      geom = mj_scene.geoms[mj_scene.ngeom]
      mj_scene.ngeom += 1
      mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_BOX.value,
        half_size,
        center_world,
        rot.reshape(-1),
        rgba,
      )
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR


def cage_drop(
  env,
  max_outside_steps: int = CAGE_DROP_MAX_OUTSIDE_STEPS,
) -> torch.Tensor:
  """Terminate when the shared cage counter reaches threshold."""
  counter = read_cage_penalty_counter(env)
  if counter is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return counter >= max_outside_steps

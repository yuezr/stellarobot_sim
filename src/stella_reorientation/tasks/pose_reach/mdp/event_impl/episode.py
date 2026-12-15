# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import torch

from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  active_default_root_state,
  clear_active_root_velocity,
  read_active_root_ang_vel_w,
  read_active_root_lin_vel_w,
  write_active_root_pose,
  write_active_root_velocity,
)
from stella_reorientation.tasks.pose_reach.mdp.curriculums import get_curriculum_value
from stella_reorientation.tasks.pose_reach.mdp.event_impl.curriculum import (
  _get_total_training_steps,
)
from stella_reorientation.tasks.pose_reach.mdp.event_impl.state import (
  get_pose_reach_event_state,
)
from stella_reorientation.tasks.pose_reach.mdp.event_utils import (
  get_linear_progress,
  resolve_env_ids,
)
from stella_reorientation.utils.math import random_quat_uniform


def reset_object_orientation(env, env_ids, pos_noise: float = 0.01) -> None:
  """Reset every env's *own* object with a random SO(3) orientation, small noise.

  Per family, not per scene: the default pose a reset falls back to is the one the
  family's entity was built with, so an env holding the 44 mm cube must reset to
  the 44 mm cube's grasp site rather than to some other family's. Both the read
  and the write go through the accessor, so nothing here names an entity.

  The drawn orientation is uniform SO(3), which is **not a grasp**: it is a
  randomly oriented object dropped at the grasp site. That is why the grasp cache
  pops this event rather than running after it, and why play -- which skipped the
  cache until 2026-10-13 -- opened every episode on an object leaving the hand
  (``gaiapro_hand_pose_reach_env_cfg`` carries the measurement).
  """
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  # ``default_root_state`` carries no env-origin offset, hence the addition below.
  default_state = active_default_root_state(env, env_ids).clone()

  default_state[:, 3:7] = random_quat_uniform(env_ids.numel(), env.device)

  positions = default_state[:, :3] + env.scene.env_origins[env_ids]
  if pos_noise > 0.0:
    positions += (
      torch.rand(env_ids.numel(), 3, device=env.device) * 2.0 - 1.0
    ) * pos_noise

  default_state[:, 7:] = 0.0

  write_active_root_pose(
    env,
    torch.cat([positions, default_state[:, 3:7]], dim=-1),
    env_ids=env_ids,
  )
  clear_active_root_velocity(env, env_ids=env_ids)


def reset_disturbance_caches(env, env_ids) -> None:
  """Reset disturbance observation caches to zero."""
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  state = get_pose_reach_event_state(env)
  assert state.pert_force_dir is not None
  assert state.pert_velocity_cache is not None
  state.pert_force_dir[env_ids] = 0.0
  state.pert_velocity_cache[env_ids] = 0.0


def reset_joint_acc_cache(
  env,
  env_ids,
) -> None:
  """Reset joint acceleration cache on episode reset."""
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  state = get_pose_reach_event_state(env)
  if state.prev_joint_vel is None:
    return

  state.prev_joint_vel[env_ids] = 0.0


def apply_velocity_disturbance(
  env,
  env_ids,
  min_speed: float = 0.05,
  max_speed: float = 0.15,
  warmup_time_s: float = 3.0,
  warmup_frac: float = 0.05,
  rampup_frac: float = 0.80,
  adaptive_curriculum_term: str = "",
) -> None:
  """Apply an instantaneous random velocity to the object on interval trigger."""
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  linear_progress = get_linear_progress(
    env,
    warmup_frac=warmup_frac,
    rampup_frac=rampup_frac,
    total_steps=_get_total_training_steps(),
  )
  adaptive_scale = 1.0
  if adaptive_curriculum_term:
    adaptive_scale = get_curriculum_value(env, adaptive_curriculum_term, 1.0)

  curr_max_speed = (
    float(min_speed)
    + (float(max_speed) - float(min_speed)) * linear_progress * adaptive_scale
  )
  state = get_pose_reach_event_state(env)
  assert state.pert_force_dir is not None
  assert state.pert_velocity_cache is not None

  episode_time = env.episode_length_buf[env_ids].float() * env.step_dt
  active_mask = episode_time >= float(warmup_time_s)
  active_local = active_mask.nonzero(as_tuple=False).reshape(-1)

  state.pert_force_dir[env_ids] = 0.0
  state.pert_velocity_cache[env_ids] = 0.0

  if active_local.numel() == 0:
    return

  active_env_ids = env_ids[active_local]

  vel_dir = torch.randn((active_env_ids.numel(), 3), device=env.device)
  vel_dir = vel_dir / vel_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  speed = torch.empty(active_env_ids.numel(), 1, device=env.device).uniform_(
    float(min_speed),
    max(float(min_speed), curr_max_speed),
  )
  velocity = vel_dir * speed

  state.pert_force_dir[active_env_ids] = vel_dir
  state.pert_velocity_cache[active_env_ids] = torch.cat(
    [velocity, torch.zeros_like(velocity)],
    dim=-1,
  )

  # Same quantity as ``EntityData.root_link_vel_w`` (lin from cvel->world, ang
  # straight from cvel), assembled through the accessor so a mixed-family batch
  # perturbs each env's own object. ``write_active_root_velocity`` mirrors
  # ``write_root_velocity``'s world->body angular conversion.
  root_vel = torch.cat(
    [read_active_root_lin_vel_w(env), read_active_root_ang_vel_w(env)], dim=-1
  )[active_env_ids].clone()
  root_vel[:, :3] += velocity
  write_active_root_velocity(env, root_vel, env_ids=active_env_ids)

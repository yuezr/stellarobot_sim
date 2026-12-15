# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

from stella_reorientation.tasks.pose_reach.pose_reach_constants import (
  TAG_IN_PALM_POS as _TAG_IN_PALM_POS,
)
from stella_reorientation.tasks.pose_reach.pose_reach_constants import (
  TAG_IN_PALM_QUAT_WXYZ as _TAG_IN_PALM_QUAT_WXYZ,
)
from stella_reorientation.utils.math import random_quat_uniform

from .active_object import (
  active_body_id,
  active_collision_geom_id,
  read_active_root_ang_vel_w,
  read_active_root_lin_vel_w,
  read_active_root_pos_w,
  read_active_root_quat_w,
)
from .cage import CAGE_DROP_MAX_OUTSIDE_STEPS, read_cage_penalty_counter
from .event_impl.state import get_pose_reach_event_state
from .goal_sampling import ROT_LIMIT_MAX_RAD, TRANS_LIMIT_MAX_M

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def _tag_in_palm_pose(device: torch.device | str, dtype: torch.dtype = torch.float32):
  pos = torch.tensor(_TAG_IN_PALM_POS, device=device, dtype=dtype)
  quat = torch.tensor(_TAG_IN_PALM_QUAT_WXYZ, device=device, dtype=dtype)
  return pos, quat


def _palm_pose_to_tag_pose(palm_pos_w: torch.Tensor, palm_quat_w: torch.Tensor):
  """Compose palm world pose with hardcoded tag-in-palm offset to get tag world pose.

  Args:
    palm_pos_w: (..., 3) palm_link position in world frame.
    palm_quat_w: (..., 4) palm_link orientation in world frame (wxyz).

  Returns:
    tag_pos_w (..., 3), tag_quat_w (..., 4) in world frame.
  """
  tag_in_palm_pos, tag_in_palm_quat = _tag_in_palm_pose(
    palm_pos_w.device, palm_pos_w.dtype
  )
  shape = palm_pos_w.shape[:-1]
  tag_in_palm_pos_b = tag_in_palm_pos.expand(*shape, 3)
  tag_in_palm_quat_b = tag_in_palm_quat.expand(*shape, 4)
  tag_pos_w = palm_pos_w + quat_apply(palm_quat_w, tag_in_palm_pos_b)
  tag_quat_w = quat_mul(palm_quat_w, tag_in_palm_quat_b)
  return tag_pos_w, tag_quat_w


def joint_pos_target_error(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Normalized joint position error: current_normalized - target_normalized."""
  asset: Entity = env.scene[asset_cfg.name]
  action_term = env.action_manager.get_term("joint_pos")
  actuated_ids = action_term.target_ids

  joint_pos = asset.data.joint_pos[:, actuated_ids]
  soft_limits = asset.data.soft_joint_pos_limits[:, actuated_ids]
  center = 0.5 * (soft_limits[..., 0] + soft_limits[..., 1])
  half_range = 0.5 * (soft_limits[..., 1] - soft_limits[..., 0])
  normalized_pos = ((joint_pos - center) / (half_range + 1e-6)).clamp(-1.0, 1.0)

  target = action_term.processed_action
  normalized_target = ((target - center) / (half_range + 1e-6)).clamp(-1.0, 1.0)

  return normalized_pos - normalized_target


_DEFAULT_PALM_CFG = SceneEntityCfg("robot", body_names=(".*_palm_link",))


def _resolve_palm_body_id(robot: Entity, cfg: SceneEntityCfg) -> int:
  """Resolve palm body index from cfg.

  Manager resolves SceneEntityCfg objects passed via term ``params``, but default
  kwarg values stay unresolved (``body_ids`` remains ``slice(None)``). Fall back to
  ``find_bodies`` so the obs functions work whether or not the caller supplied a
  resolved cfg via params.
  """
  body_ids = cfg.body_ids
  if isinstance(body_ids, slice):
    resolved, _ = robot.find_bodies(cfg.body_names)
    return int(resolved[0])
  return int(body_ids[0])


def cube_pos_in_tag(
  env,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
  injection_prob: float = 0.0,
) -> torch.Tensor:
  """Cube root position expressed in the tag frame.

  Returned shape ``(num_envs, 3)``. The tag frame is reconstructed from
  palm world pose via the hardcoded rigid transform (see ``_TAG_IN_PALM_*``);
  in real deploy this corresponds to the AprilTag mounted on the wrist.
  Compared to the previous ``cube_pos_ref_error`` formulation, no constant
  reference offset is subtracted — the policy sees the cube's absolute
  position in tag frame, which generalizes to randomized cube spawn locations.

  Args:
    injection_prob: probability of replacing per env with a random vector in
      [-0.5, 0.5]^3 (prevents over-reliance on the cube tracking signal).
  """
  robot: Entity = env.scene[robot_cfg.name]
  palm_id = _resolve_palm_body_id(robot, robot_cfg)
  palm_pos_w = robot.data.body_link_pose_w[:, palm_id, :3]
  palm_quat_w = robot.data.body_link_pose_w[:, palm_id, 3:7]
  tag_pos_w, tag_quat_w = _palm_pose_to_tag_pose(palm_pos_w, palm_quat_w)

  # Per-env: each env tracks the object it is actually holding.
  cube_pos_w = read_active_root_pos_w(env)
  cube_pos_tag = quat_apply_inverse(tag_quat_w, cube_pos_w - tag_pos_w)

  if injection_prob > 0 and env.scene.device != "meta":
    n = cube_pos_tag.shape[0]
    mask = torch.rand(n, 1, device=cube_pos_tag.device) < injection_prob
    rand_pos = torch.empty_like(cube_pos_tag).uniform_(-0.5, 0.5)
    cube_pos_tag = torch.where(mask, rand_pos, cube_pos_tag)

  return cube_pos_tag


def goal_rot_err_6d(
  env,
  command_name: str,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
  injection_prob: float = 0.0,
  noise_std: float = 0.0,
) -> torch.Tensor:
  """6D rotation error in tag frame: ``mat(cube_tag * goal_tag^-1)[3:9]``.

  Matches the deploy obs where both cube and
  goal quaternions are received in tag frame and the residual rotation is taken
  as ``cube * goal^-1``. In sim, both quats are first transformed from world to
  tag frame using the hardcoded palm→tag rigid transform.

  Args:
    injection_prob: probability of replacing with random orientation error per env
      (prevents policy from over-relying on cube tracking signal).
    noise_std: Gaussian std **at full range**. Held as a fixed fraction of the
      live rotation limit instead of a constant: the effective std is
      ``noise_std * rot_limit_env / ROT_LIMIT_MAX_RAD``.

      A constant std does not survive the curriculum. Of the six returned
      entries exactly two are always 1.0; the other four carry the residual with
      magnitude ~ the error angle, and the error is bounded by the stage limit --
      5 deg (0.087 rad) at the start. A fixed std of 0.05 there gives an SNR of
      **1.7**: the error the stage is entirely about is buried in the noise, and
      no amount of reward shaping can pull a signal the actor cannot see out of
      it. The ratio is against the *error*, not against the success criterion --
      the criterion is a fixed 10 deg now and would not have moved anyway.

      Scaling by the live limit keeps the noise-to-range ratio invariant (0.05 is
      1.6 % of the pi rad full range, and the same 1.6 % of a 5 deg first stage),
      and is a **bit-exact no-op at full range**, so play/eval and any
      full-range training are unchanged. It does mean the early stages carry a
      cleaner signal than the last one does -- deliberately: what the noise
      guards against is over-trusting a *precise* tracking signal, and precision
      is what the late stages are for. Pass 0.0 to disable.
  """
  command = env.command_manager.get_term(command_name)
  robot: Entity = env.scene[robot_cfg.name]
  palm_id = _resolve_palm_body_id(robot, robot_cfg)
  palm_pos_w = robot.data.body_link_pose_w[:, palm_id, :3]
  palm_quat_w = robot.data.body_link_pose_w[:, palm_id, 3:7]
  _, tag_quat_w = _palm_pose_to_tag_pose(palm_pos_w, palm_quat_w)

  tag_quat_inv = quat_inv(tag_quat_w)
  cube_in_tag = quat_mul(tag_quat_inv, read_active_root_quat_w(env))
  goal_in_tag = quat_mul(tag_quat_inv, command.goal_quat)
  q_err_tag = quat_mul(cube_in_tag, quat_inv(goal_in_tag))

  rot = matrix_from_quat(q_err_tag)
  ori_error = rot.reshape(*rot.shape[:-2], 9)[..., 3:]

  if injection_prob > 0 and env.scene.device != "meta":
    n = ori_error.shape[0]
    mask = torch.rand(n, 1, device=ori_error.device) < injection_prob
    rand_quat = random_quat_uniform(n, device=ori_error.device)
    rand_rot = matrix_from_quat(rand_quat)
    rand_error = rand_rot.reshape(*rand_rot.shape[:-2], 9)[..., 3:]
    ori_error = torch.where(mask, rand_error, ori_error)

  if noise_std > 0.0 and env.scene.device != "meta":
    scale = (command.rot_limit_env / ROT_LIMIT_MAX_RAD).unsqueeze(-1)
    ori_error = ori_error + noise_std * scale * torch.randn_like(ori_error)

  return ori_error


def goal_pos_err_in_tag(
  env,
  command_name: str,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
  injection_prob: float = 0.0,
  noise_halfwidth: float = 0.0,
) -> torch.Tensor:
  """Position residual to the goal, in the tag frame: ``cube_tag - goal_tag``.

  The translation half of ``goal_rot_err_6d``: both positions are expressed in the
  same tag frame the deploy residual uses, and the difference is taken there -- so
  the same wrist DR that moves the rotation error moves this one, and the policy
  sees the two halves of the 6D goal in one frame.

  Computed live from the goal's **world** pose rather than from the value recorded
  when it was sampled: the tag frame lives on the hand, so a goal anchored in it
  would stop being perturbed by wrist motion, which is not the task.

  Returned shape ``(num_envs, 3)``.

  Args:
    injection_prob: probability of replacing per env with a random vector in
      ``[-0.5, 0.5]^3``, matching ``cube_pos_in_tag``.
    noise_halfwidth: half-width of the uniform noise **at full range**, applied
      as ``noise_halfwidth * trans_limit_env / TRANS_LIMIT_MAX_M``, so
      ``U(-h, h)`` with ``h = noise_halfwidth`` reproduces the registered
      full-range noise exactly. See :func:`goal_rot_err_6d` for why the scale
      follows the curriculum: the residual is bounded by the stage limit, so the
      limit is what sets the signal-to-noise ratio. The success criterion is not a
      candidate for the same job -- it is a fixed 10 mm at every stage, so the
      limit is the only live stage signal on this side.
  """
  command = env.command_manager.get_term(command_name)
  robot: Entity = env.scene[robot_cfg.name]
  palm_id = _resolve_palm_body_id(robot, robot_cfg)
  palm_pos_w = robot.data.body_link_pose_w[:, palm_id, :3]
  palm_quat_w = robot.data.body_link_pose_w[:, palm_id, 3:7]
  tag_pos_w, tag_quat_w = _palm_pose_to_tag_pose(palm_pos_w, palm_quat_w)

  cube_pos_tag = quat_apply_inverse(tag_quat_w, read_active_root_pos_w(env) - tag_pos_w)
  goal_pos_tag = quat_apply_inverse(tag_quat_w, command.goal_pos - tag_pos_w)
  pos_error = cube_pos_tag - goal_pos_tag

  if injection_prob > 0 and env.scene.device != "meta":
    n = pos_error.shape[0]
    mask = torch.rand(n, 1, device=pos_error.device) < injection_prob
    rand_pos = torch.empty_like(pos_error).uniform_(-0.5, 0.5)
    pos_error = torch.where(mask, rand_pos, pos_error)

  if noise_halfwidth > 0.0 and env.scene.device != "meta":
    half = (noise_halfwidth * command.trans_limit_env / TRANS_LIMIT_MAX_M).unsqueeze(-1)
    pos_error = pos_error + half * torch.empty_like(pos_error).uniform_(-1.0, 1.0)

  return pos_error


def palm_rot_6d_w(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Palm (robot root) orientation as 6D rotation in world frame.

  Privileged critic obs giving full 3-DOF wrist orientation awareness under
  arbitrary wrist DR — disambiguates rotation around the gravity axis, which
  ``projected_gravity_b`` (only 2 DOF) cannot. 6D representation is the last
  2 rows of the rotation matrix (matches ``goal_rot_err_6d`` convention) and
  is more numerically stable for NN inputs than raw quaternions.
  """
  asset: Entity = env.scene[asset_cfg.name]
  palm_quat_w = asset.data.root_link_quat_w
  rot = matrix_from_quat(palm_quat_w)
  return rot.reshape(*rot.shape[:-2], 9)[..., 3:]


def previous_raw_action(env) -> torch.Tensor:
  """Previous raw policy action before any environment-side processing."""
  return env.action_manager.prev_action


def command_state_progress(
  env,
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """Critic-only: state machine progress and episode context (4D).

  Returns [hold_progress, window_progress, episode_progress, goal_reach_count].
  Not manually normalized — critic obs_normalization handles scaling.
  """
  command = env.command_manager.get_term(command_name)
  hold_progress = command.hold_counter.float() / max(command.cfg.success_hold_steps, 1)
  window_progress = command.reward_window_timer.float() / max(
    command.cfg.goal_switch_delay, 1
  )
  episode_progress = env.episode_length_buf.float() / env.max_episode_length
  goal_count = command.goal_reach_count.float()
  return torch.stack(
    [hold_progress, window_progress, episode_progress, goal_count], dim=-1
  )


def cage_counter_progress(
  env, max_outside_steps: int = CAGE_DROP_MAX_OUTSIDE_STEPS
) -> torch.Tensor:
  """Critic-only: soft cage penalty counter progress (N, 1).

  Reads env._cage_penalty_counter set by CageEscapePenalty each step.
  Gradual decay when inside (not instant reset), so counter > 0 can
  mean "recently outside" even if currently inside.

  Normalized by the *drop* threshold rather than an arbitrary scale, so 1.0 is
  the value at which the episode ends and ``cage_drop`` fires -- which makes the
  feature readable as "how close this env is to losing the object" instead of
  only as an ordinal.
  """
  counter = read_cage_penalty_counter(env)
  if counter is None:
    return torch.zeros((env.num_envs, 1), device=env.device)
  return (counter.float() / max(max_outside_steps, 1)).clamp(max=1.0).unsqueeze(-1)


def perturbation_direction(env) -> torch.Tensor:
  """Force perturbation direction (3D, MJX-aligned).

  Returns (num_envs, 3). Zeros if disturbance wrench has not been initialized.
  """
  return get_pose_reach_event_state(env).pert_force_dir


def perturbation_velocity(env) -> torch.Tensor:
  """Velocity disturbance impulse: concat([linvel(3), zeros(3)]).

  Returns (num_envs, 6). Zeros if disturbance has not been initialized.
  """
  return get_pose_reach_event_state(env).pert_velocity_cache


def joint_pos_limit_normalized(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Joint positions normalized by soft joint limits to [-1, 1]."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  soft_limits = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
  center = 0.5 * (soft_limits[..., 0] + soft_limits[..., 1])
  half_range = 0.5 * (soft_limits[..., 1] - soft_limits[..., 0])
  return ((joint_pos - center) / (half_range + 1e-6)).clamp(-1.0, 1.0)


def root_lin_vel_w(env) -> torch.Tensor:
  """Held object's root linear velocity in world frame."""
  return read_active_root_lin_vel_w(env)


def root_ang_vel_w(env) -> torch.Tensor:
  """Held object's root angular velocity in world frame."""
  return read_active_root_ang_vel_w(env)


def body_pos_rel(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  offset: tuple[float, float, float] = (0.0, 0.0, 0.5),
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  offset_tensor = torch.tensor(offset, device=asset.data.body_link_pos_w.device)
  return (
    asset.data.body_link_pos_w[:, asset_cfg.body_ids]
    - env.scene.env_origins.unsqueeze(1)
    - offset_tensor
  ).flatten(start_dim=1)


def dr_params_privileged(
  env,
  robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Critic-only: DR parameter scale factors (6D, no history).

  Returns [friction_scale, object_mass_scale, kp_scale, kd_scale,
           dof_damping_scale, object_size_scale] as ratios to defaults.

  The object half is per-env: ``active_body_id``/``active_collision_geom_id``
  resolve each env's own family, so the two columns describe the geometry that env
  is actually holding rather than family 0's. Note ``object_size_scale`` is only
  meaningful for the primitive families -- ``geom_size`` is not read by GJK for a
  mesh, so for those families this column is legitimately 1.0 and carries no
  information (see ``ShapeFamily.collision_kind``).
  """
  if env.scene.device == "meta":
    return torch.ones((env.num_envs, 6), device=env.device)

  robot: Entity = env.scene[robot_cfg.name]
  n = env.num_envs
  env_ids = torch.arange(n, device=env.device, dtype=torch.long)

  # --- friction: geom_friction[env, geom, 0] (tangential) ---
  robot_geom_ids = robot.indexing.geom_ids[robot_cfg.geom_ids].long()
  env_g, geom_g = torch.meshgrid(env_ids, robot_geom_ids, indexing="ij")
  cur_friction = env.sim.model.geom_friction[env_g, geom_g, 0]
  def_friction = env.sim.get_default_field("geom_friction")[robot_geom_ids, 0]
  friction_ratio = (cur_friction / def_friction.clamp_min(1e-8)).mean(
    dim=-1, keepdim=True
  )

  # --- object_mass: body_mass[env, active_body(env)] ---
  obj_body_ids = active_body_id(env)
  cur_mass = env.sim.model.body_mass[env_ids, obj_body_ids]
  def_mass = env.sim.get_default_field("body_mass")[obj_body_ids]
  mass_ratio = (cur_mass / def_mass.clamp_min(1e-8)).unsqueeze(-1)

  # --- kp: actuator_gainprm[env, actuator, 0] ---
  robot_act_ids = robot.indexing.ctrl_ids[robot_cfg.actuator_ids].long()
  env_a, act_a = torch.meshgrid(env_ids, robot_act_ids, indexing="ij")
  cur_kp = env.sim.model.actuator_gainprm[env_a, act_a, 0]
  def_kp = env.sim.get_default_field("actuator_gainprm")[robot_act_ids, 0]
  kp_ratio = (cur_kp / def_kp.clamp_min(1e-8)).mean(dim=-1, keepdim=True)

  # --- kd: actuator_biasprm[env, actuator, 2] ---
  # biasprm[:,2] is negative (e.g. -0.1); clamp(max=-1e-8) keeps it negative
  # and prevents divide-by-zero without flipping sign.
  cur_kd = env.sim.model.actuator_biasprm[env_a, act_a, 2]
  def_kd = env.sim.get_default_field("actuator_biasprm")[robot_act_ids, 2]
  kd_ratio = (cur_kd / def_kd.clamp(max=-1e-8)).mean(dim=-1, keepdim=True)

  # --- dof_damping: dof_damping[env, joint_v_adr] ---
  robot_jnt_ids = robot.indexing.joint_v_adr[robot_cfg.joint_ids].long()
  env_j, jnt_j = torch.meshgrid(env_ids, robot_jnt_ids, indexing="ij")
  cur_damp = env.sim.model.dof_damping[env_j, jnt_j]
  def_damp = env.sim.get_default_field("dof_damping")[robot_jnt_ids]
  damp_ratio = (cur_damp / def_damp.clamp_min(1e-8)).mean(dim=-1, keepdim=True)

  # --- object_size: geom_size[env, active_collision_geom(env)] ---
  obj_geom_ids = active_collision_geom_id(env)
  cur_size = env.sim.model.geom_size[env_ids, obj_geom_ids]
  def_size = env.sim.get_default_field("geom_size")[obj_geom_ids]
  # Flatten all size dims of the geom → scalar per env, always (N, 1)
  size_ratio = (cur_size / def_size.clamp_min(1e-8)).reshape(n, -1).mean(
    dim=-1, keepdim=True
  )

  return torch.cat(
    [friction_ratio, mass_ratio, kp_ratio, kd_ratio, damp_ratio, size_ratio], dim=-1
  )

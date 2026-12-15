# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""PoseReach task metrics — action smoothness + cage/contact diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude

from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  active_collision_geom_id,
  active_collision_radius,
  read_active_root_pos_w,
  read_active_root_quat_w,
)
from stella_reorientation.tasks.pose_reach.mdp.grasp_quality import (
  FORCE_SATURATION,
  grip_quality,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_JERK_PREV_DELTA_ATTR = "_metrics_prev_action_delta"


def _get_action_delta(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return action_t - action_{t-1}, shape (num_envs, action_dim)."""
  action = env.action_manager.action
  prev_action = env.action_manager.prev_action
  return action - prev_action


# ---------------------------------------------------------------------------
# Public metric functions
# ---------------------------------------------------------------------------


def action_delta_rms(env: ManagerBasedRlEnv) -> torch.Tensor:
  """RMS of first-order action difference per environment.

  Returns (num_envs,) tensor of ``sqrt(mean((a_t - a_{t-1})^2))``.
  """
  delta = _get_action_delta(env)
  # mean over action dims, then sqrt -> RMS per env
  return torch.sqrt(torch.mean(delta * delta, dim=-1))


def action_jerk_rms(env: ManagerBasedRlEnv) -> torch.Tensor:
  """RMS of second-order action difference (jerk proxy) per environment.

  Computes ``sqrt(mean((delta_t - delta_{t-1})^2))`` where
  ``delta_t = action_t - action_{t-1}``.

  Uses ``env._metrics_prev_action_delta`` to cache the previous delta;
  initialised to zeros on first call or after reset.
  """
  delta = _get_action_delta(env)

  # Retrieve or initialise previous delta cache
  cached_delta: torch.Tensor | None = getattr(env, _JERK_PREV_DELTA_ATTR, None)
  if cached_delta is None or cached_delta.shape != delta.shape:
    prev_delta: torch.Tensor = torch.zeros_like(delta)
  else:
    prev_delta = cached_delta

  # Clear cache for envs that just reset
  if hasattr(env, "reset_buf"):
    reset_mask = env.reset_buf.bool()
    if reset_mask.any():
      prev_delta = prev_delta.clone()
      prev_delta[reset_mask] = 0.0

  jerk = delta - prev_delta
  # Update cache for next step
  setattr(env, _JERK_PREV_DELTA_ATTR, delta.clone())

  return torch.sqrt(torch.mean(jerk * jerk, dim=-1))


# ---------------------------------------------------------------------------
# Cage / contact metrics
# ---------------------------------------------------------------------------


def cage_escape_frequency(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """1.0 if cube is outside AABB cage this step, else 0.0.

  Averaged over episode steps → fraction of steps outside.
  """
  counter = getattr(env, "_cage_penalty_counter", None)
  if counter is None:
    return torch.zeros(env.num_envs, device=env.device)
  return (counter > 0).float()


def fingertip_contact_count(
  env: "ManagerBasedRlEnv",
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("tip_object_contact"),
) -> torch.Tensor:
  """Number of fingertips in contact with cube this step.

  Averaged over episode steps → mean contact count (0–5 range).
  """
  sensor = env.scene[sensor_cfg.name]
  if sensor.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  return torch.sum((sensor.data.found > 0).float(), dim=-1)


def palm_contact_force(
  env: "ManagerBasedRlEnv",
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_contact"),
) -> torch.Tensor:
  """Palm-face/cube contact force this step, in newtons.

  The raw quantity ``palm_contact_penalty`` normalises and clamps, logged
  un-normalised because the two answer different questions: the reward column
  (``Episode_Reward/palm_contact``) says what the term *charged*, and it saturates
  at 1.0, so from it alone a 1.0 N cradle and a 4 N press look identical. This one
  says how hard the palm is actually being pushed, which is what tells a reader
  whether the policy is grazing the palm (tens of mN) or resting on it (half a
  newton: the 50 g cube's own weight).

  Read against the cube's weight, not against zero: the interesting threshold is
  "is the palm carrying the cube", and that is 0.49 N for the 43 mm / 50 g
  training cube.

  Averages over the episode's steps like every other metric here, so a term that
  fires on a minority of steps reads as a fraction of its peak rather than as a
  spike. Zero when the sensor has not published yet.
  """
  sensor = env.scene[sensor_cfg.name]
  if sensor.data.force is None:
    return torch.zeros(env.num_envs, device=env.device)
  return torch.linalg.vector_norm(sensor.data.force, dim=-1).sum(dim=-1)


def grasp_quality(
  env: "ManagerBasedRlEnv",
  robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("grasp_wrench_contact"),
  f_sat: float = FORCE_SATURATION,
) -> torch.Tensor:
  """POISE Eq. (8)'s ``Q_t``, per environment.

  The metrics manager averages over the episode's steps, which is the same
  quantity Table III reports ("averaged over equal-length training windows"),
  so this column and the paper's ``Q`` are directly comparable. That is the
  point of logging it: it is the only reading that can falsify the scale of
  ``f_sat``, the object-size normalization or the cone convention *without*
  training first.

  Reads live ``geom_friction`` rather than a constant because the hand's
  friction is domain-randomized on reset. MuJoCo combines two geoms' friction
  element-wise by taking the **maximum**, not the product, so the coefficient
  the cone should use is ``max(hand, object)`` -- and reading only the object's
  would be wrong whenever the DR pulls the two close together.
  """
  sensor = env.scene[sensor_cfg.name]
  data = sensor.data
  if any(
    getattr(data, f) is None for f in ("force", "pos", "normal", "tangent", "found")
  ):
    return torch.zeros(env.num_envs, device=env.device)

  robot = env.scene[robot_cfg.name]
  n = env.num_envs
  env_ids = torch.arange(n, device=env.device, dtype=torch.long)

  # Slot i is primary i, and both the sensor's primary list and ``cfg.geom_ids``
  # come from the same ``find_geoms`` call over the same pattern -- so the hand
  # geom's own friction is available per slot rather than only as a max over the
  # whole hand. That distinction is not cosmetic: friction is domain-randomized
  # per geom, so taking the max would widen every contact's cone to the widest
  # geom on the hand and inflate ``Q``.
  hand_geom_ids = robot.indexing.geom_ids[robot_cfg.geom_ids].long()
  env_g, geom_g = torch.meshgrid(env_ids, hand_geom_ids, indexing="ij")
  hand_mu = env.sim.model.geom_friction[env_g, geom_g, 0]  # (n, n_hand_geoms)

  object_geom_ids = active_collision_geom_id(env)
  object_mu = env.sim.model.geom_friction[env_ids, object_geom_ids, 0].unsqueeze(-1)

  slots = data.force.shape[1]
  if hand_mu.shape[1] == slots:
    mu = torch.maximum(hand_mu, object_mu)
  else:
    # Never silently pair a slot with the wrong geom: fall back to the widest
    # cone on the hand, which is conservative in the sense that it cannot make
    # the grasp look worse than it is.
    mu = torch.maximum(hand_mu.amax(dim=-1, keepdim=True), object_mu).expand(-1, slots)

  quality, _, _ = grip_quality(
    force=data.force,
    pos=data.pos,
    normal=data.normal,
    tangent=data.tangent,
    mu=mu,
    object_pos=read_active_root_pos_w(env),
    object_quat=read_active_root_quat_w(env),
    object_radius=active_collision_radius(env),
    found=data.found,
    f_sat=f_sat,
  )
  return quality


# ---------------------------------------------------------------------------
# Torque / joint dynamics metrics
# ---------------------------------------------------------------------------

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def torque_saturation_ratio(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  threshold_frac: float = 0.9,
) -> torch.Tensor:
  """Fraction of actuators exceeding threshold_frac of their force limit.

  Averaged over episode steps → mean saturation ratio (0–1).
  Falls back to zero if force_limit unavailable.
  """
  robot = env.scene[asset_cfg.name]
  torques = robot.data.actuator_force[:, asset_cfg.actuator_ids]
  # force_limit lives on individual actuator instances, not Entity.
  # NOTE: cat order assumes robot.actuators matches actuator_ids index space.
  # Safe for single actuator group (Gaia20 Hand); may need reorder for multi-group.
  limits_list = [getattr(act, "force_limit", None) for act in robot.actuators]
  if any(lim is None for lim in limits_list):
    return torch.zeros(env.num_envs, device=env.device)
  limits = torch.cat(limits_list, dim=-1)[:, asset_cfg.actuator_ids]
  saturated = (torques.abs() > threshold_frac * limits).float()
  return saturated.mean(dim=-1)


def joint_acceleration_rms(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """RMS of joint accelerations across all joints.

  Averaged over episode steps → mean joint acceleration RMS.
  """
  robot = env.scene[asset_cfg.name]
  acc = robot.data.joint_acc[:, asset_cfg.joint_ids]
  return torch.sqrt(torch.mean(acc * acc, dim=-1))


def joint_vel_rms(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Mean joint velocity RMS across all joints (detects "freeze" policy).

  Averaged over episode steps. Near-zero = policy learned to freeze.
  """
  robot = env.scene[asset_cfg.name]
  vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sqrt(torch.mean(vel * vel, dim=-1))


# ---------------------------------------------------------------------------
# Cube stability metrics
# ---------------------------------------------------------------------------

def cube_height_above_palm(
  env: "ManagerBasedRlEnv",
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Cube position along palm normal direction (palm-frame z), gravity-invariant.

  Returns palm-frame z component of cube position relative to palm: positive =
  cube is along palm's local +z direction (i.e. "above" the palm regardless of
  wrist orientation), negative = below. Uses the palm's quaternion to project,
  so it is invariant to arbitrary wrist DR (world-z does not need to align with
  palm normal).

  Averaged over episode steps. Large positive = unstable lift.
  """
  robot = env.scene[robot_cfg.name]
  cube_pos_w = read_active_root_pos_w(env)
  palm_pos_w = robot.data.body_link_pose_w[:, robot_cfg.body_ids[0], :3]
  palm_quat_w = robot.data.body_link_pose_w[:, robot_cfg.body_ids[0], 3:7]
  cube_in_palm = quat_apply_inverse(palm_quat_w, cube_pos_w - palm_pos_w)
  return cube_in_palm[:, 2]


def cube_distance_to_palm(
  env: "ManagerBasedRlEnv",
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Signed distance from object centre to the palm along the palm normal (+X).

  The palm frame's +X axis is perpendicular to the palm plane (points out of the
  palm surface toward the object), so ``cube_in_palm[:, 0]`` is the true "height
  above the palm" — how far the object centre sits off the palm along its normal,
  gravity-invariant under wrist DR. This is the quantity the pose editor reports
  as ``palm-frame delta x`` (e.g. +0.092 m at the calibrated grasp). Distinct
  from ``cube_height_above_palm``, which reports the palm-frame **z** component
  (the in-plane offset along the finger direction), not the normal.
  """
  robot = env.scene[robot_cfg.name]
  cube_pos_w = read_active_root_pos_w(env)
  palm_pos_w = robot.data.body_link_pose_w[:, robot_cfg.body_ids[0], :3]
  palm_quat_w = robot.data.body_link_pose_w[:, robot_cfg.body_ids[0], 3:7]
  cube_in_palm = quat_apply_inverse(palm_quat_w, cube_pos_w - palm_pos_w)
  return cube_in_palm[:, 0]


def finger_collision_frequency(
  env: "ManagerBasedRlEnv",
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_collision"),
) -> torch.Tensor:
  """1.0 if any finger-finger self-collision this step, else 0.0.

  Averaged over episode steps → fraction of steps with self-collision.
  """
  sensor = env.scene[sensor_cfg.name]
  if sensor.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  return (torch.sum((sensor.data.found > 0).float(), dim=-1) > 0).float()


# ---------------------------------------------------------------------------
# Pose-reach tracking metrics
# ---------------------------------------------------------------------------
#
# These are the *step-averaged* counterparts of ``Metrics/pose_reach_command/*``,
# and the distinction is not cosmetic: that group is published only from
# ``CommandTerm.reset`` (``command_manager.py``: ``compute()`` publishes nothing),
# so every number in it is a **snapshot taken at the instant episodes end**, over
# the envs that happened to reset that step. An episode usually ends with the goal
# it failed to reach still pending, so that group reads systematically worse than
# the policy actually is -- ``ori_error 0.45`` / ``pos_error 25.5 mm`` alongside
# ``in_success_window 0.005`` is what a policy that satisfies the criterion ~30%
# of steps looks like from there. The metrics below are evaluated every step and
# averaged over the episode like everything else here, so they answer the
# question the snapshots cannot: *how often*, not *at the end*.
#
# They change nothing the policy optimises -- no reward, no termination, no
# observation reads them.


def _pose_reach_command(env: "ManagerBasedRlEnv", command_name: str):
  return env.command_manager.get_term(command_name)


def pose_ori_error_deg(
  env: "ManagerBasedRlEnv",
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """POISE's ``e_r`` in degrees, this step.

  ``quat_error_magnitude`` reports the rotation angle in radians; the criterion
  it is compared against (10 deg) and the curriculum's ``rot_limit`` are both
  logged in degrees, so converting here keeps this column directly readable
  against them. Compare against ``Metrics/pose_reach_command/ori_threshold``
  (0.1745 rad = 10 deg) rather than against a literal.
  """
  command = _pose_reach_command(env, command_name)
  ori_err = quat_error_magnitude(read_active_root_quat_w(env), command.goal_quat_w)
  return torch.rad2deg(ori_err)


def pose_pos_error_mm(
  env: "ManagerBasedRlEnv",
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """POISE's ``e_p`` in millimetres, this step.

  World-frame distance from the object to the goal, which equals the palm-frame
  one -- the transform between them is rigid. Computed here from public parts
  rather than by calling the command's private ``_position_error()`` so the two
  cannot drift apart silently; they are the same expression.
  """
  command = _pose_reach_command(env, command_name)
  err = read_active_root_pos_w(env) - command.goal_pos_w
  return torch.linalg.vector_norm(err, dim=-1) * 1000.0


def in_tolerance_frac(
  env: "ManagerBasedRlEnv",
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """1.0 if the object satisfies **both** thresholds this step, else 0.0.

  Averaged over the episode's steps this is POISE's ``s_t`` -- the fraction of
  steps the criterion holds. It is the one number that separates "the policy is
  not tracking" from "the policy tracks, just not often enough to clear the
  curriculum gate": a frozen hand sits near its draw-time error (~32 deg /
  ~11 mm) and cannot be in tolerance at all, so anything well above zero here is
  motion that is at least sometimes in the right place.

  Read it against ``Curriculum/goal_curriculum/rot_judged_rate``, which gates on
  the same condition restricted to the at-limit bucket.
  """
  command = _pose_reach_command(env, command_name)
  return command.within_threshold.float()


def within_tol_run(
  env: "ManagerBasedRlEnv",
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """``hold_counter``: steps in tolerance so far on the current goal.

  This is a *counter*, not a run length -- averaging a ramp gives roughly half
  the mean run (a run of ``L`` steps contributes ``0..L-1``), so read it as
  ``2 *`` the reported value when comparing against ``success_hold_steps``.

  Read it against ``in_tolerance_frac``: their ratio is what says whether the
  missing successes are *rare* tolerance (low frac) or tolerance that keeps
  *breaking before the hold completes* (frac healthy, this small).
  """
  command = _pose_reach_command(env, command_name)
  return command.hold_counter.float()


def pose_success_rate(
  env: "ManagerBasedRlEnv",
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """1.0 on the step a hold completes, else 0.0.

  ``command.success_achieved`` is the one-shot flag, which by construction is
  raised on exactly one step per success, so averaging it gives successes *per
  step*. Multiply by the episode length for successes per episode -- the same
  quantity as ``Episode_Metrics/goal_reach_count`` x2, which is the cross-check
  that this column and the reward identity agree.
  """
  command = _pose_reach_command(env, command_name)
  return command.success_achieved.float()


# ---------------------------------------------------------------------------
# Episode-level progress metrics
# ---------------------------------------------------------------------------


def cube_survival_steps(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Current episode step count (proxy for cube survival time).

  Averaged over episode steps → monotonic proxy for cube survival time
  (the underlying counter grows linearly until reset).
  """
  return env.episode_length_buf.float()


def success_interval(
  env: "ManagerBasedRlEnv",
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """Steps since last goal switch (sawtooth proxy for success interval).

  Averaged over episode steps → ≈ interval/2 when switching is regular.
  Inflated when no success occurs (timer grows monotonically). Interpret
  as rough trend indicator, not exact interval.
  """
  command = env.command_manager.get_term(command_name)
  return command.goal_timer.float()


def curriculum_progress(
  env: "ManagerBasedRlEnv",
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """Goals reached so far this episode, per env.

  Named ``goal_reach_count`` in the registration and ``curriculum_progress``
  here, which is a leftover from when a ``success_curriculum`` term read it: it
  does not measure curriculum progress, and since the POISE rewrite there is no
  threshold schedule for it to track -- the criterion is a fixed 10 deg / 10 mm
  and the stage is scheduled on the *sampling* side
  (``AdaptiveGoalCurriculum``). Read it as a goal count, and read the curriculum
  off ``Curriculum/goal_curriculum/*``.
  """
  command = env.command_manager.get_term(command_name)
  # goal_reach_count as proxy for curriculum progress
  return command.goal_reach_count.float()

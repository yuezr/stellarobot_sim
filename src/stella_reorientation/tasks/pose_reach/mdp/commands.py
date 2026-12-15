# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_error_magnitude,
  quat_inv,
  quat_mul,
)

from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  active_collision_radius,
  get_active_object_layout,
  read_active_root_pos_w,
  read_active_root_quat_w,
)
from stella_reorientation.tasks.pose_reach.mdp.command_visualization import (
  PoseReachCommandVisualization,
)
from stella_reorientation.tasks.pose_reach.mdp.curriculums import get_goal_limits
from stella_reorientation.tasks.pose_reach.mdp.event_utils import resolve_env_ids
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  AXES,
  DEFAULT_MAX_ATTEMPTS,
  NUM_BUCKETS,
  PROJECTION_BLOCKED,
  PROJECTION_CAP_BLOCKED,
  PROJECTION_MOVED,
  ROT_LIMIT_MAX_RAD,
  ROT_LIMIT_STEP_RAD,
  TRANS_LIMIT_MAX_M,
  TRANS_LIMIT_STEP_M,
  GoalWorkspace,
  amplitude_buckets,
  bucket_counter_attrs,
  get_goal_workspace,
  project_into_workspace,
  sample_admissible_goal_offsets,
  sample_admissible_goal_rotation,
)
from stella_reorientation.tasks.pose_reach.pose_reach_constants import (
  TAG_IN_PALM_POS as _TAG_IN_PALM_POS,
)
from stella_reorientation.tasks.pose_reach.pose_reach_constants import (
  TAG_IN_PALM_QUAT_WXYZ as _TAG_IN_PALM_QUAT_WXYZ,
)

if TYPE_CHECKING:
  from typing import Any, Callable

  import viser


class InHandPoseReachCommand(CommandTerm):
  """6D pose reaching command with hold-and-advance goal progression.

  The goal is a full 6D pose held **in the palm frame** -- POISE Eq. (1)'s
  ``^H T_O,g = (^H p_g, ^H R_g)`` -- and expressed into the world from the palm's
  *current* pose every step. Both halves are drawn against **this rollout's** stage
  limits:

    goal_quat_palm = object_quat_palm * q(uniform axis, angle = amp_rot)
    anchor_palm    = project_into_workspace(ref_pos_palm)
    goal_pos_palm  = anchor_palm + offset(amp_trans)
    goal_quat_w    = palm_quat_w * goal_quat_palm      # re-expressed every step
    goal_pos_w     = palm_pos_w + palm_quat_w @ goal_pos_palm

  Both halves are anchored to the **object as it is at the draw**: the rotation is
  the object's own palm-relative orientation composed with a rotation of ``amp_rot``,
  the position is the object's own grasp position plus an offset of ``amp_trans``. At
  zero amplitude the goal *is* where the object already is, on both halves, and
  ``amp`` is the distance from the object rather than from any frame of the hand.

  The one qualification is the anchor: an object whose *own* position is not a legal
  in-hand pose cannot be reached by any offset drawn from it, so the anchor is
  projected into the workspace first and the offsets are measured from the
  projection. Where that fires, ``amp`` is the distance from the *repaired* anchor
  rather than from the object, so the object's travel to the goal carries the repair
  distance on top of the offset -- see :func:`project_into_workspace`, and the
  "Known limits" section of ``docs/tasks/gaiapro-pose-reach.md`` for the bound.

  **On the 2026-10-08 hammer it fires on every draw**, and the cause is the tuned
  grasp, not the mechanism: that pose puts the object's origin at ``y = -33.5`` mm
  against a ``-23`` mm wall and ``x = 102.4`` mm against a ``100`` mm one, so it
  starts outside the box by ~10 mm and the cache collected from it inherits that
  (98 % of resets land outside; the cache is built from poses the collector now
  accepts *because* the repair can fix them). Measured at the first reset of a
  256-env run: nominal ``amp_trans`` 10 mm and drawn offset median 5.6 mm, but
  **actual travel median 14.2 mm, max 23.5 mm, with 226 of 256 envs starting
  further from their goal than the 10 mm position threshold.** So stage 1 is a
  hold only when the grasp is interior to the box -- for the cube it was, with
  7.9 mm to spare -- and here it is a few-millimetre move. The repair distance is
  bounded by the same cap the projection is (``radius + base_margin``), which is
  what keeps the extra travel from being unbounded rather than merely non-zero;
  ``Metrics/.../anchor_projected_frac`` is the disclosure.

  That anchoring is what makes the amplitude a difficulty schedule. With the rotation
  drawn **against the tag frame** instead -- a fixed orientation welded to the wrist,
  so that ``amp`` is the angle from *that* rather than from the object -- ``amp``
  would stop being the distance the object has to travel: the grasped object sits a
  median 16.8 deg away from the tag frame (measured over the grasp cache), so a
  "5 deg" first stage would demand a 17.6 deg reorientation while wearing a 5 deg
  label. The label and the difficulty would be two different quantities, and the
  curriculum would sit at stage 1 until the policy learned the hardest tolerance in
  the whole schedule.

  Why the goal is *stored* palm-relative when a world pose would give the same numbers
  on this rig: the wrist here is a fixed base (``auto_wrap_fixed_base_mocap`` -- no
  wrist actuator, no free joint; a 60-step random-action probe moves the palm's world
  pose by exactly 0.0 m), so a world-frozen goal and a palm-anchored one are
  numerically identical today. They stop agreeing the moment the wrist moves, and the
  paper defines the error palm-relative for that reason: ``e_p = ||^H p_t - ^H p_g||``
  is *invariant* under arm motion, because the object and the palm ride with it, while
  a world-frozen goal's error is not -- it would be reducible by swinging the arm
  instead of by moving the object in the hand, which is the opposite of the task
  ("a fixed-wrist hand moving an already-grasped object ... using only finger
  motions", Sec. III). Storing the pose in the frame the paper defines it in keeps
  that true by construction rather than by the accident of a welded base.

  The tag frame still *expresses* both errors (``goal_rot_err_6d``,
  ``goal_pos_err_in_tag``) and is still the frame deploy receives the goal in. It
  differs from the palm frame by a constant rigid transform, so it is the expression
  frame, not the anchor; the two are independent, and only the anchor has to follow
  the object for ``amp`` to mean anything.

  ``amp_rot`` / ``amp_trans`` come from the amplitude mixture in
  :mod:`...mdp.goal_sampling` -- 0.6 near the stage boundary, 0.3 in the range
  earlier stages exposed, 0.1 exactly at the limit -- drawn against **this
  rollout's** stage limits.

  Three properties are load-bearing and easy to "optimise" away:

    * **One rollout, one limit.** ``rot_limit_env`` / ``trans_limit_env`` are
      read from :func:`...mdp.curriculums.get_goal_limits` in :meth:`reset` and
      nowhere else. Goals advance *inside* a rollout through the same sampler, so
      re-reading the curriculum there would let a bump earned by another env of
      the same family move this env's limit mid-episode. POISE Sec. IV-C
      schedules the amplitude per rollout, not per goal; the *amplitude* is
      redrawn per goal against that fixed limit.
    * **One rollout, one threshold.** Success thresholds are the fixed caps,
      written once in :meth:`_enter_rollout` -- POISE Sec. V-A fixes them at
      10 deg / 10 mm for the whole schedule, so they do not track ``L``. The
      point of pinning them per rollout is that a threshold moving inside a
      rollout would make "hold for N steps" mean N steps of a different
      predicate.
    * **Rejection redraws the position only.** The workspace test is a
      palm-frame AABB of bounding spheres, so it does not depend on the goal's
      orientation.

  Everything sampled here lands in the **palm** frame -- the goal itself, the
  workspace it is tested against, and the reference it is measured from. The tag
  frame is a constant rigid transform away and is only ever an expression, so a
  uniform-axis rotation and a uniform-direction offset are the same draw in
  either; the goal is stored palm-relative because that is the frame the paper's
  error is defined in, not because the draw would come out differently.
  """

  cfg: InHandPoseReachCommandCfg

  def __init__(self, cfg: InHandPoseReachCommandCfg, env):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.robot_entity_name]
    palm_ids, _ = self.robot.find_bodies(cfg.palm_body_pattern)
    if not palm_ids:
      raise ValueError(
        f"InHandPoseReachCommand: no palm body matched pattern "
        f"'{cfg.palm_body_pattern}' on entity '{cfg.robot_entity_name}'."
      )
    self.palm_body_id = int(palm_ids[0])

    # The goal's **source of truth**: POISE Eq. (1)'s palm-relative pose. The
    # world pair below is a cache re-expressed from these every step, and is what
    # the observations, the reward, the ghost and the eval tooling all read --
    # see :meth:`_express_goal_in_world` for why the cache exists and why it is
    # refreshed rather than written once at the draw.
    self.goal_quat_palm = torch.zeros(self.num_envs, 4, device=self.device)
    self.goal_quat_palm[:, 0] = 1.0
    self.goal_pos_palm = torch.zeros(self.num_envs, 3, device=self.device)
    self.goal_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
    self.goal_quat_w[:, 0] = 1.0
    self.goal_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.goal_pos_tag = torch.zeros(self.num_envs, 3, device=self.device)
    self.ref_pos_tag = torch.zeros(self.num_envs, 3, device=self.device)
    """The anchor the position goal was drawn from, in the tag frame -- the
    object's grasp pose when the goal was drawn, or its projection into the
    workspace if that pose was not legal, kept so a goal can be audited against
    what it was measured from. It is what ``goal_pos_tag`` is an offset from, so
    the two are equal at zero amplitude whether or not the anchor had to move;
    the projection's own distance is what it no longer records."""

    # This rollout's stage limits and the thresholds derived from them. Seeded at
    # the full range rather than the 5 deg starting limit because that is what a
    # run with no curriculum (play, eval, deployment -- ``cfg.curriculum.clear()``)
    # samples, and because ``__init__`` runs before the curriculum manager exists
    # (``manager_based_rl_env.py:309`` vs ``:329``). Both are overwritten by the
    # first :meth:`reset`, which every env gets before its first step.
    self.rot_limit_env = torch.full(
      (self.num_envs,), ROT_LIMIT_MAX_RAD, device=self.device
    )
    self.trans_limit_env = torch.full(
      (self.num_envs,), TRANS_LIMIT_MAX_M, device=self.device
    )
    self.ori_threshold_env = torch.full(
      (self.num_envs,), cfg.success_threshold, device=self.device
    )
    self.pos_threshold_env = torch.full(
      (self.num_envs,), cfg.pos_success_threshold, device=self.device
    )

    # Which bucket each axis's current goal came from, and the per-episode
    # evidence the goal curriculum reads. Attribute *names* come from
    # ``bucket_counter_attrs`` so the two modules cannot drift; the curriculum
    # refuses to construct if they are missing
    # (``AdaptiveGoalCurriculum._validate_command``).
    self.rot_bucket = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.trans_bucket = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    for axis in AXES:
      attempts_attr, successes_attr = bucket_counter_attrs(axis)
      setattr(
        self,
        attempts_attr,
        torch.zeros((NUM_BUCKETS, self.num_envs), device=self.device),
      )
      setattr(
        self,
        successes_attr,
        torch.zeros((NUM_BUCKETS, self.num_envs), device=self.device),
      )

    # Goal-sampling quality: draws per goal, and how often the workspace refused
    # the object's placement. A workspace or margin set too tight shows up here
    # and nowhere else -- the sampler degrades quietly by design.
    self._episode_goal_draws = torch.zeros(self.num_envs, device=self.device)
    self._episode_goal_count = torch.zeros(self.num_envs, device=self.device)
    self._episode_goal_rejected = torch.zeros(self.num_envs, device=self.device)

    # The handle constraint's own pair, kept apart from the position sampler's.
    # ``_episode_handle_draws`` counts orientation draws per goal, so a value
    # above 1.0 is exactly "how much work the constraint cost"; the rejected
    # count is the residue the redraw budget could not fix.
    self._episode_handle_draws = torch.zeros(self.num_envs, device=self.device)
    self._episode_handle_rejected = torch.zeros(self.num_envs, device=self.device)

    # How often the *anchor* was not a legal in-hand pose, and why the repair did
    # or did not happen. Split by reason rather than lumped into one "abandoned"
    # count: a cap-blocked anchor means the point was not a grasp pose, and a
    # blocked one means the march could not leave a groove -- different problems
    # with different fixes, and a single number would hide which one is happening.
    self._episode_anchor_moved = torch.zeros(self.num_envs, device=self.device)
    self._episode_anchor_cap_blocked = torch.zeros(self.num_envs, device=self.device)
    self._episode_anchor_blocked = torch.zeros(self.num_envs, device=self.device)
    self._episode_goals_left_illegal = torch.zeros(self.num_envs, device=self.device)

    self.hold_counter = torch.zeros(
      self.num_envs, dtype=torch.int32, device=self.device
    )
    self.goal_timer = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
    self.goal_reach_count = torch.zeros(
      self.num_envs, dtype=torch.int32, device=self.device
    )

    # Two-phase state machine
    self.in_success_window = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.window_timer = torch.zeros(
      self.num_envs, dtype=torch.int32, device=self.device
    )

    # Pre-reset snapshot of window_timer for reward computation
    self._reward_window_timer = torch.zeros(
      self.num_envs, dtype=torch.int32, device=self.device
    )

    # Reward hold counter: only increments when in_success_window AND within_threshold
    self.reward_hold_counter = torch.zeros(
      self.num_envs, dtype=torch.int32, device=self.device
    )
    self._reward_hold_counter_snapshot = torch.zeros(
      self.num_envs, dtype=torch.int32, device=self.device
    )

    # One-shot event flags (overwritten every step in _update_command)
    self._success_achieved = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._goal_switched = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._within_threshold = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )

    self.metrics["goal_reach_count"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["ori_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["pos_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["ori_threshold"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["pos_threshold"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["goal_draws"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["goal_inadmissible_frac"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["goal_handle_redraws"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["goal_handle_rejected_frac"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["hold_counter"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["goal_timer"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["in_success_window"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["window_timer"] = torch.zeros(self.num_envs, device=self.device)

    # A timeout at or below the successful cycle would expire goals out from under
    # the very policies reaching them -- ``goal_reach_count`` would then count a
    # mixture of reaches and expiries with no way to tell them apart from the log.
    # Checked here rather than in a test because it is a property of two numbers
    # in *different* configs (this one and the sim), which no single config
    # review can see.
    if self.cfg.goal_switch_timeout > 0.0:
      cycle_steps = self.cfg.success_hold_steps + self.cfg.goal_switch_delay
      timeout_steps = self._max_goal_steps()
      if timeout_steps <= cycle_steps:
        raise ValueError(
          f"goal_switch_timeout={self.cfg.goal_switch_timeout}s is "
          f"{timeout_steps} steps at dt={self._env.step_dt}, which does not clear "
          f"the {cycle_steps}-step successful cycle "
          f"(success_hold_steps + goal_switch_delay): a goal would expire while "
          f"the policy was reaching it. Raise it, or set 0 to disable."
        )

    # The handle constraint's threshold is an angle between two directions, so
    # anything outside [0, 90] is either a no-op (0) or unsatisfiable (negative,
    # or above the 90 the abs-folded measure can reach) -- and both would be
    # silent: 0 passes everything, and above 90 nothing survives the redraw
    # budget, which degrades into "keep the last draw" rather than raising.
    if self.cfg.handle_axis_local is not None and not (
      0.0 <= self.cfg.min_handle_off_wrist_z_deg <= 90.0
    ):
      raise ValueError(
        f"min_handle_off_wrist_z_deg={self.cfg.min_handle_off_wrist_z_deg} must "
        f"lie within [0, 90]: the handle is folded to a line, so the measure "
        f"cannot exceed 90 and any threshold past it accepts nothing."
      )

    self._visualization = PoseReachCommandVisualization(
      mesh_name=self.cfg.visual_mesh_name
    )

  @property
  def command(self) -> torch.Tensor:
    """The rotation half of the goal, ``(num_envs, 4)``.

    The 6D goal is split rather than concatenated because every existing reader
    wants one half in its own shape (``goal_rot_err_6d`` takes the quaternion,
    the position error takes the vector); ``goal_quat``/``goal_pos`` name them.
    """
    return self.goal_quat_w

  @property
  def goal_quat(self) -> torch.Tensor:
    return self.goal_quat_w

  @property
  def goal_pos(self) -> torch.Tensor:
    """``(num_envs, 3)`` world-frame goal position."""
    return self.goal_pos_w

  def _express_goal_in_world(self, env_ids: torch.Tensor | None = None) -> None:
    """Write ``goal_quat_w`` / ``goal_pos_w`` from the palm-relative goal.

    ``goal_*_palm`` is the source of truth and these two are the cache every
    reader in the repo takes (observations, reward, ghost, eval tooling). The
    cache is refreshed from the palm's **current** pose rather than written once
    at the draw, which is the whole content of "anchored to the wrist": a goal
    that has to be held at a fixed pose *relative to the hand* must move with the
    hand. Class docstring has the argument, and what a world-frozen goal would
    cost instead.
    """
    ids: slice | torch.Tensor = slice(None) if env_ids is None else env_ids
    pose = self.robot.data.body_link_pose_w[ids, self.palm_body_id]
    palm_pos_w, palm_quat_w = pose[:, :3], pose[:, 3:7]
    self.goal_quat_w[ids] = quat_mul(palm_quat_w, self.goal_quat_palm[ids])
    self.goal_pos_w[ids] = palm_pos_w + quat_apply(palm_quat_w, self.goal_pos_palm[ids])

  def _update_metrics(self) -> None:
    # ``CommandTerm.compute`` runs this *before* ``_update_command``
    # (``command_manager.py``), so the cache has to be refreshed on this path too
    # -- otherwise the logged ``ori_error`` / ``pos_error`` would be measured
    # against a goal expressed from the previous step's palm pose.
    self._express_goal_in_world()
    self.metrics["goal_reach_count"] = self.goal_reach_count.float()
    ori_err = quat_error_magnitude(read_active_root_quat_w(self._env), self.goal_quat_w)
    self.metrics["ori_error"] = ori_err
    self.metrics["pos_error"] = self._position_error()
    # ``.clone()`` is load-bearing, not tidiness. ``CommandTerm.reset`` zeroes
    # every value in ``self.metrics`` **in place** (``command_manager.py``:101-104),
    # and this term writes the caps into these two buffers and *then* calls
    # ``super().reset()``. Handing it the buffer itself is a write-through: every
    # env opens its episode with a criterion of ``err < 0``, which a vector norm
    # can never satisfy -- so ``within_threshold`` is false for the whole episode
    # and no run can ever record a success. The write is invisible in the log,
    # because the value is read one line before it is zeroed: ``Metrics/.../
    # ori_threshold`` reports a healthy 0.1745 for the entire run.
    #
    # These two are the only aliases in this dict. Everything else is either a
    # computed tensor (``ori_error``, ``goal_draws``) or ``.float()`` on an
    # int32/bool counter, which copies rather than returning ``self``.
    self.metrics["ori_threshold"] = self.ori_threshold_env.clone()
    self.metrics["pos_threshold"] = self.pos_threshold_env.clone()
    goals = self._episode_goal_count.clamp_min(1.0)
    self.metrics["goal_draws"] = self._episode_goal_draws / goals
    # Two different questions, so two keys. ``goal_inadmissible_frac`` keeps the
    # meaning it has always had -- the goal handed to the policy is not a legal
    # in-hand pose -- and is now the *residue* that neither the redraws nor the
    # projection could fix, so a run before and after the projection can be read
    # against each other. What the redraws alone could not do is its own key,
    # because a non-zero value there is now expected and useful rather than a
    # failure: it is how often the anchor needed repairing. Publishing the second
    # number under the first name would have made every older run incomparable.
    self.metrics["goal_inadmissible_frac"] = self._episode_goals_left_illegal / goals
    self.metrics["goal_redraws_exhausted_frac"] = self._episode_goal_rejected / goals
    # Orientation draws per goal. 1.0 means the handle constraint never fired --
    # either it is off (a family with no handle) or every first draw already
    # cleared it. Above 1.0 is the cost of it, and at a high stage limit it is
    # the number that says the boundary band is being redrawn away.
    self.metrics["goal_handle_redraws"] = self._episode_handle_draws / goals
    self.metrics["goal_handle_rejected_frac"] = (
      self._episode_handle_rejected / goals
    )
    self.metrics["anchor_projected_frac"] = self._episode_anchor_moved / goals
    self.metrics["anchor_projection_cap_blocked_frac"] = (
      self._episode_anchor_cap_blocked / goals
    )
    self.metrics["anchor_projection_blocked_frac"] = (
      self._episode_anchor_blocked / goals
    )
    self.metrics["hold_counter"] = self.hold_counter.float()
    self.metrics["goal_timer"] = self.goal_timer.float()
    self.metrics["in_success_window"] = self.in_success_window.float()
    self.metrics["window_timer"] = self.window_timer.float()
    self._visualization.update_status_gui(
      num_envs=self.num_envs,
      policy_status_for_env=self._policy_status_for_env,
    )

  def _position_error(self) -> torch.Tensor:
    """``(num_envs,)`` distance from the object to the goal -- POISE's ``e_p``.

    Taken in the world frame, which is the same number as the paper's
    ``||^H p_t - ^H p_g||``: a rigid transform between two points preserves their
    distance, and ``goal_pos_w`` is that same goal re-expressed from the palm. So
    this is the palm-frame error, measured where the cached pose already is,
    rather than a world-frame stand-in for it.
    """
    return torch.linalg.vector_norm(
      read_active_root_pos_w(self._env) - self.goal_pos_w, dim=-1
    )

  # -- stage limits ----------------------------------------------------------

  def reset(self, env_ids=None) -> dict[str, float]:
    """Episode reset: adopt this rollout's stage limits, then resample.

    The limits are read here and **not** in :meth:`_resample_command`, which is
    also the goal-advance path inside an episode. Re-reading there would let a
    bump another env of the same family earned move this env's limit mid-rollout,
    which is exactly what "once rollout, one limit" forbids.

    Also the only place the per-episode bucket counters are cleared: they
    accumulate over the whole episode because the curriculum is called at the
    episode boundary and needs the whole episode's evidence.
    """
    env_ids = resolve_env_ids(self._env, env_ids)
    self._enter_rollout(env_ids)
    return super().reset(env_ids)

  def _enter_rollout(self, env_ids: torch.Tensor) -> None:
    layout = get_active_object_layout(self._env)
    shape_ids = layout.shape_ids[env_ids]
    rot_limits, trans_limits = get_goal_limits(self._env)
    self.rot_limit_env[env_ids] = rot_limits[shape_ids]
    self.trans_limit_env[env_ids] = trans_limits[shape_ids]

    # Fixed, not derived from the stage. POISE Sec. V-A measures success at
    # **10 mm / 10 deg for N = 20 consecutive steps**, full stop -- the same
    # criterion at every curriculum stage, which is what makes "success rate"
    # comparable across a run and against the paper's Table III.
    #
    # What this replaces derived the threshold from the stage limit as
    # ``min(cap, frac * L)``. The objection to a fixed criterion was that a goal
    # drawn 5 deg from the object is *already* inside a fixed 10 deg threshold,
    # so the first stage would call a motionless object a success and the
    # curriculum would advance on evidence nobody produced.
    #
    # That is a correct description of the outcome and a wrong reading of the
    # schedule. It assumes goals are spread uniformly over the stage, where a
    # goal inside the criterion is an accident of the draw. The sampler is a
    # per-stage mixture instead: 0.9 of the first stage's draws fall in
    # ``[0, L)`` and 0.1 sit exactly at ``L``, so goals inside a 10 deg criterion
    # *are* stage 1. POISE means the first stage to be passed quickly -- it opens
    # at 5 deg precisely so its frontier success rate can climb on goals it can
    # already satisfy, and the run earns its success rate at a stage whose
    # boundary is not already inside the criterion. A floor forbidding draws
    # inside the threshold cannot coexist with that: at ``L = 5 deg`` it exceeds
    # the limit, so every draw clamped to ``L`` -- one goal, repeated, for a
    # whole stage, and stage 1 became the full task.
    #
    # A fixed 10 deg is not the old no-op either: ``ori_threshold_env`` is no
    # longer read by the reward (``pose_reach_reward`` is a pure exponential), so
    # nothing downstream is scaled by it.
    #
    # ``ori_threshold_env`` / ``pos_threshold_env`` are still *buffers* rather
    # than constants because three readers want the per-env shape:
    # ``within_threshold``, the metrics, and the policy-status report. They
    # always hold the caps.
    self.ori_threshold_env[env_ids] = self.cfg.success_threshold
    self.pos_threshold_env[env_ids] = self.cfg.pos_success_threshold

    for axis in AXES:
      for attr in bucket_counter_attrs(axis):
        getattr(self, attr)[:, env_ids] = 0.0
    self._episode_goal_draws[env_ids] = 0.0
    self._episode_goal_count[env_ids] = 0.0
    self._episode_goal_rejected[env_ids] = 0.0
    self._episode_handle_draws[env_ids] = 0.0
    self._episode_handle_rejected[env_ids] = 0.0
    self._episode_anchor_moved[env_ids] = 0.0
    self._episode_anchor_cap_blocked[env_ids] = 0.0
    self._episode_anchor_blocked[env_ids] = 0.0
    self._episode_goals_left_illegal[env_ids] = 0.0

  def _workspace(self) -> GoalWorkspace:
    """The palm-frame goal workspace, built once from the compiled hand.

    Built lazily on the first resample rather than in ``__init__``: the base is
    the palm *and the proximal phalanges*, whose pose depends on the grasp, and
    the reset events that put the hand there have not run when the command term is
    constructed (``_reset_idx`` applies them before it resets the command
    manager).

    ``get_goal_workspace`` caches on the env, so this is an attribute read and a
    margin comparison after the first call -- the geometry it reads is static.
    """
    return get_goal_workspace(
      self._env,
      base_body_patterns=self.cfg.base_body_patterns,
      palm_body_pattern=self.cfg.palm_body_pattern,
    )

  # -- sampling --------------------------------------------------------------

  def _sample_goal_in_palm(self, env_ids: torch.Tensor) -> None:
    """Draw one 6D goal per env, in the palm frame, against this rollout's limits.

    Writes ``goal_quat_palm`` / ``goal_pos_palm`` and then expresses them into the
    world for the same step's readers. The workspace the position has to land in
    is a palm-frame AABB, and the paper's goal is a palm-frame pose, so the draw
    happens in that frame and is never converted to an intermediate one; the tag
    frame's pose is recorded alongside as a mirror of the expression frame the
    observations and deploy use.

    The position half is drawn in three steps rather than one: the anchor (the
    object's current palm-frame position) is projected into the workspace, the
    offsets are drawn from that anchor, and if the redraw budget runs out with the
    goal still illegal the goal itself is projected on the same terms. The first
    projection is what makes the draw reachable at all -- offsets are measured
    *from* the anchor, so an illegal anchor cannot be escaped by redrawing -- and
    the third is the backstop for the case the redraws could not cover. See
    :func:`project_into_workspace` for both, and
    :meth:`_update_metrics` for the counters that say how often each fired.
    """
    n = len(env_ids)
    if n == 0:
      return
    device = self.device

    # Every read below is a *world pose* (``body_link_pose_w``, the object's
    # ``xpos``), and world poses are only recomputed by a forward. The reset
    # events that place the per-env grasp write ``qpos`` and nothing forwards
    # afterwards, while ``_reset_idx`` runs the command manager last of all the
    # managers -- so at rollout start these reads return the **pre-reset** state:
    # the hand at its init pose and the object at its authored default. The goal
    # was landing ~0.5 m from the held object instead of within ``L`` of it,
    # which silently makes the translation half unreachable at any stage (its
    # initial error is then hundreds of millimetres, so the boundary success rate
    # the curriculum watches stays pinned at zero), and leaves the rotation half
    # drawn against the wrong tag orientation. One forward per goal draw fixes
    # both; goals are drawn at reset and on completion, not per step.
    self._env.sim.forward()

    # No floors. A draw may land inside the stage's own success threshold, and at
    # the first stage that is the point rather than a leak -- see
    # :meth:`_enter_rollout`. The amplitude is still bounded by the stage limit,
    # so once ``L`` exceeds the criterion no draw is inside it by accident.
    amp_rot, bucket_rot = amplitude_buckets(
      n,
      self.rot_limit_env[env_ids],
      torch.tensor(ROT_LIMIT_STEP_RAD, device=device),
      device=device,
    )
    amp_trans, bucket_trans = amplitude_buckets(
      n,
      self.trans_limit_env[env_ids],
      torch.tensor(TRANS_LIMIT_STEP_M, device=device),
      device=device,
    )

    palm_pose_w = self.robot.data.body_link_pose_w[env_ids, self.palm_body_id]
    palm_pos_w, palm_quat_w = palm_pose_w[:, :3], palm_pose_w[:, 3:7]
    tag_in_palm_pos = torch.tensor(
      _TAG_IN_PALM_POS, device=device, dtype=palm_pos_w.dtype
    ).expand(n, 3)
    tag_in_palm_quat = torch.tensor(
      _TAG_IN_PALM_QUAT_WXYZ, device=device, dtype=palm_quat_w.dtype
    ).expand(n, 4)

    object_pos_w = read_active_root_pos_w(self._env)[env_ids]
    object_quat_w = read_active_root_quat_w(self._env)[env_ids]
    workspace = self._workspace()
    radius = active_collision_radius(self._env)[env_ids]

    # Anchor first. The offsets below are drawn *from* this point, so if the
    # object's own position is not a legal in-hand pose then no draw from it can
    # be -- redrawing moves the offset, not the origin. Repairing here is what
    # makes ``admissible`` mean something: measured at zero action, every goal
    # that came out illegal had an illegal anchor (there were no steps at all
    # where the goal was bad and the anchor was good). It is a no-op, bitwise,
    # for the overwhelming majority of draws.
    ref_pos_palm, anchor_state = project_into_workspace(
      quat_apply_inverse(palm_quat_w, object_pos_w - palm_pos_w),
      radius,
      workspace,
      max_step_m=self.cfg.max_goal_projection_m,
    )
    self.ref_pos_tag[env_ids] = quat_apply_inverse(
      tag_in_palm_quat, ref_pos_palm - tag_in_palm_pos
    )

    # Rotation: angle exactly the drawn amplitude, composed onto the object's
    # *own* orientation -- in the palm frame, which is where the goal lives.
    # Anchoring here is what makes ``amp_rot`` the angle between the goal and the
    # object; see the class docstring for what anchoring it to the tag frame
    # instead costs the curriculum.
    #
    # The axis comes from ``GOAL_ROT_AXIS``: uniform on the sphere (the paper), or
    # one fixed **palm-frame** axis -- (1, 0, 0), the palm normal, on a hand whose
    # palm faces up, i.e. a horizontal spin in place. Which side of the composition
    # a fixed axis takes is decided inside ``sample_goal_rotation``, because only
    # left-composing it means "fixed relative to the hand"; with a uniform axis the
    # two sides give the same distribution (a uniform axis is invariant under any
    # fixed rotation), which is why the choice is invisible until the axis is
    # restricted.
    object_quat_palm = quat_mul(quat_inv(palm_quat_w), object_quat_w)
    # The handle constraint rides here rather than as a separate rejection pass
    # because it changes *which amplitude was drawn*: a refused goal is redrawn
    # from the mixture, and ``amp_rot`` / ``bucket_rot`` have to come back with
    # it or the curriculum would be counting a goal against a frontier it was
    # not drawn at. Off for a family with no handle, where this is bitwise the
    # plain ``sample_goal_rotation`` call it replaced.
    (
      goal_quat_palm,
      amp_rot,
      bucket_rot,
      handle_left_violating,
      handle_draws,
    ) = sample_admissible_goal_rotation(
      n,
      amp_rot,
      bucket_rot,
      self.rot_limit_env[env_ids],
      ROT_LIMIT_STEP_RAD,
      object_quat_palm,
      handle_axis_local=self.cfg.handle_axis_local,
      min_off_z_deg=self.cfg.min_handle_off_wrist_z_deg,
      max_attempts=self.cfg.max_goal_sample_attempts,
      device=device,
    )
    self.goal_quat_palm[env_ids] = goal_quat_palm

    # Position: the reference is the *projected* anchor from above -- the object's
    # current grasp position when that is legal, and its repair when it is not --
    # so the goal is an offset from where the object actually is rather than from
    # a fixed anchor, which is what makes a zero-amplitude position goal "stay
    # put". The sampler is called with the anchor and not the raw object position
    # on purpose: ``ref_pos_tag`` was written from the former, and a goal measured
    # off the latter would make the two disagree by the projection distance.
    offset_palm, admissible, draws = sample_admissible_goal_offsets(
      ref_pos_palm,
      amp_trans,
      radius,
      workspace,
      max_attempts=self.cfg.max_goal_sample_attempts,
    )
    goal_palm = ref_pos_palm + offset_palm

    # Backstop. ``sample_admissible_goal_offsets`` gives back its last draw
    # whether or not it is legal, so a spent redraw budget still lands here with
    # an illegal goal; projecting it is the same repair as the anchor's, on the
    # same terms and the same cap. Only the rejected rows are touched, so an
    # accepted draw keeps its bitwise value -- and the rows where the projection
    # is refused too keep the sampler's last draw, which is what makes this a
    # strict superset of the old behaviour rather than a redefinition of it.
    goal_left_illegal = ~admissible
    if bool(goal_left_illegal.any()):
      goal_palm, goal_state = project_into_workspace(
        goal_palm,
        radius,
        workspace,
        max_step_m=self.cfg.max_goal_projection_m,
      )
      fixed = goal_state == PROJECTION_MOVED
      goal_left_illegal = goal_left_illegal & ~fixed
    self.goal_pos_palm[env_ids] = goal_palm
    self.goal_pos_tag[env_ids] = quat_apply_inverse(
      tag_in_palm_quat, goal_palm - tag_in_palm_pos
    )

    # Expressed here as well as in ``_update_command`` so the pose is valid for a
    # reader that runs between the draw and the next compute.
    self._express_goal_in_world(env_ids)

    self.rot_bucket[env_ids] = bucket_rot
    self.trans_bucket[env_ids] = bucket_trans
    for axis, bucket in (("rot", bucket_rot), ("trans", bucket_trans)):
      attempts = getattr(self, bucket_counter_attrs(axis)[0])
      attempts[bucket, env_ids] += 1.0

    self._episode_goal_draws[env_ids] += draws.to(torch.float32)
    self._episode_goal_count[env_ids] += 1.0
    self._episode_goal_rejected[env_ids] += (~admissible).to(torch.float32)
    self._episode_handle_draws[env_ids] += handle_draws.to(torch.float32)
    self._episode_handle_rejected[env_ids] += handle_left_violating.to(torch.float32)
    # How the anchor's repair landed. Kept apart from the goal's counters: a run
    # whose ``goal_left_illegal`` is not zero is explained by which of these
    # fired, and an anchor that needed moving at all is the interesting signal.
    self._episode_anchor_moved[env_ids] += (anchor_state == PROJECTION_MOVED).to(
      torch.float32
    )
    self._episode_anchor_cap_blocked[env_ids] += (
      anchor_state == PROJECTION_CAP_BLOCKED
    ).to(torch.float32)
    self._episode_anchor_blocked[env_ids] += (anchor_state == PROJECTION_BLOCKED).to(
      torch.float32
    )
    self._episode_goals_left_illegal[env_ids] += goal_left_illegal.to(torch.float32)

  def _record_success(self, just_succeeded: torch.Tensor, axis: str) -> None:
    """Credit each success to the bucket its goal came from.

    The curriculum counts the at-limit bucket only; a success in the exposed
    range is inside the frontier and says nothing about whether the frontier
    itself has been mastered.
    """
    ids = just_succeeded.nonzero(as_tuple=False).squeeze(-1)
    if ids.numel() == 0:
      return
    bucket = self.rot_bucket[ids] if axis == "rot" else self.trans_bucket[ids]
    successes = getattr(self, bucket_counter_attrs(axis)[1])
    successes[bucket, ids] += 1.0

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._sample_goal_in_palm(env_ids)
    self.hold_counter[env_ids] = 0
    self.goal_timer[env_ids] = 0
    self.goal_reach_count[env_ids] = 0
    self.in_success_window[env_ids] = False
    self.window_timer[env_ids] = 0
    self._reward_window_timer[env_ids] = 0
    self.reward_hold_counter[env_ids] = 0
    self._reward_hold_counter_snapshot[env_ids] = 0
    self._success_achieved[env_ids] = False
    self._goal_switched[env_ids] = False
    self._within_threshold[env_ids] = False

  def _min_goal_steps(self) -> int:
    return max(int(self.cfg.min_goal_interval / self._env.step_dt), 0)

  def _max_goal_steps(self) -> int:
    return max(int(self.cfg.goal_switch_timeout / self._env.step_dt), 0)

  def _update_command(self) -> None:
    # Re-express the palm-relative goal from the palm's pose for this step before
    # anything reads it -- both errors below and every downstream reader of
    # ``goal_pos_w``. See :meth:`_express_goal_in_world`.
    self._express_goal_in_world()
    goal_timer = self.goal_timer + 1
    ori_err = quat_error_magnitude(read_active_root_quat_w(self._env), self.goal_quat_w)
    pos_err = self._position_error()
    within_threshold = (ori_err < self.ori_threshold_env) & (
      pos_err < self.pos_threshold_env
    )

    # APPROACHING phase
    approaching_mask = ~self.in_success_window

    hold_counter = torch.where(
      approaching_mask & within_threshold,
      self.hold_counter + 1,
      torch.where(
        approaching_mask, torch.zeros_like(self.hold_counter), self.hold_counter
      ),
    )

    just_succeeded = approaching_mask & (hold_counter >= self.cfg.success_hold_steps)

    in_success_window = self.in_success_window | just_succeeded
    window_timer = torch.where(
      just_succeeded, torch.zeros_like(self.window_timer), self.window_timer
    )
    hold_counter = torch.where(
      just_succeeded, torch.zeros_like(hold_counter), hold_counter
    )
    self.goal_reach_count += just_succeeded.long()

    self._success_achieved = just_succeeded
    for axis in AXES:
      self._record_success(just_succeeded, axis)

    # SUCCESS_WINDOW phase -- at most ``goal_switch_delay - 1`` steps before the
    # next goal, held only so the 45 can be read. See ``goal_switch_delay``.
    window_mask = in_success_window
    window_timer = torch.where(window_mask, window_timer + 1, window_timer)

    reward_hold_counter = torch.where(
      window_mask & within_threshold,
      self.reward_hold_counter + 1,
      self.reward_hold_counter,
    )
    reward_hold_counter = torch.where(
      just_succeeded, torch.zeros_like(reward_hold_counter), reward_hold_counter
    )

    # POISE Sec. III: "A target is reached when both errors remain within their
    # tolerances for a prescribed number of control steps. A new target is then
    # sampled without resetting the hand-object state." "Then" is the operative
    # word -- there is no dwell. The window exists only because the 45-point
    # completion bonus is read one step *stale* (``reward_manager.compute`` runs
    # before ``command_manager.compute``), so a goal retired on the success step
    # itself would have its 45 erased by the flag clearing at the bottom of this
    # method without the reward ever having seen it. ``goal_switch_delay`` is
    # therefore the smallest value that lets the bonus be paid: 2, i.e. one step
    # of dwell, because ``window_timer`` is already incremented to 1 on the
    # success step. The hand-object state is *not* reset here -- only the goal is
    # re-drawn, which is what makes successive reaches share one rollout.
    min_goal_steps = self._min_goal_steps()
    should_switch = (
      window_mask
      & (window_timer >= self.cfg.goal_switch_delay)
      & (goal_timer >= min_goal_steps)
    )

    # Expiry. The window is the other way out of a goal and it only opens on
    # success, so without this a goal the hand cannot reach is not merely missed:
    # it is the episode. ``goal_reach_count`` then measures how many goals the
    # policy *could* reach and nothing about the ones it could not, and the only
    # gradient available is the increasingly hopeless alignment kernel of one
    # stuck goal. Re-drawing bounds the loss instead of accumulating it.
    #
    # It is a sampling parameter, not a difficulty one: it changes how many goals
    # an episode contains, never how hard any single one is. It must still clear
    # the successful cycle (``success_hold_steps + goal_switch_delay`` steps, or a
    # goal would expire out from under a policy that was about to reach it), and
    # a success count is only comparable across runs that share its value.
    max_goal_steps = self._max_goal_steps()
    if max_goal_steps > 0:
      should_switch = should_switch | (goal_timer >= max_goal_steps)

    advance_ids = should_switch.nonzero(as_tuple=False).squeeze(-1)
    if advance_ids.numel() > 0:
      self._sample_goal_in_palm(advance_ids)

    self._goal_switched = should_switch

    self._reward_window_timer = window_timer.clone()
    self._reward_hold_counter_snapshot = reward_hold_counter.clone()

    in_success_window = torch.where(
      should_switch, torch.zeros_like(in_success_window), in_success_window
    )
    window_timer = torch.where(
      should_switch, torch.zeros_like(window_timer), window_timer
    )
    hold_counter = torch.where(
      should_switch, torch.zeros_like(hold_counter), hold_counter
    )
    goal_timer = torch.where(should_switch, torch.zeros_like(goal_timer), goal_timer)
    reward_hold_counter = torch.where(
      should_switch, torch.zeros_like(reward_hold_counter), reward_hold_counter
    )

    # The two event flags describe *this* goal, and on a switch step this
    # goal is gone by the end of the method -- ``_sample_goal_in_palm`` above
    # already re-drew ``goal_pos_w``. Both flags are therefore cleared for the
    # switching envs, so a reader can never pair the old goal's verdict with the
    # new goal's pose.
    #
    # This is not hypothetical. ``reward_manager.compute()`` runs *before*
    # ``command_manager.compute()`` (``manager_based_rl_env.py:433`` vs ``:449``),
    # so the reward on the step after a switch reads exactly this state: the new
    # ``goal_pos_w`` from this call together with the flags left behind here.
    # Cleared, ``goal_completion_reward`` pays nothing on that one step instead
    # of paying Eq. (7)'s ``0.5 * s_t`` for a goal the object is no longer being
    # asked about. A fresh goal *can* be within threshold -- the draw is not
    # floored, and at the first stage it usually is -- so clearing is not
    # "the value the predicate would have next step anyway". It is a choice, and
    # the right one: the hold that earns Eq. (7) has to be served against the new
    # goal, not inherited from the one just retired.
    self._within_threshold = within_threshold & ~should_switch
    self._success_achieved = self._success_achieved & ~should_switch

    self.hold_counter = hold_counter
    self.goal_timer = goal_timer
    self.in_success_window = in_success_window
    self.window_timer = window_timer
    self.reward_hold_counter = reward_hold_counter

  def _debug_vis_impl(self, visualizer) -> None:
    self._visualization.draw_debug_visuals(
      visualizer=visualizer,
      num_envs=self.num_envs,
      palm_pose_w=self.robot.data.body_link_pose_w[:, self.palm_body_id, :],
      goal_pos_w=self.goal_pos_w,
      goal_quat_w=self.goal_quat_w,
      policy_status_for_env=self._policy_status_for_env,
    )

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx,
    on_change: "Callable[[], None] | None" = None,
    request_action: "Callable[[str, Any], None] | None" = None,
  ) -> None:
    """Viser controls for this term: a read-only status panel, nothing more.

    ``on_change`` / ``request_action`` are accepted because
    ``CommandManager.create_gui`` passes them unconditionally, but neither is
    used here. They exist for terms whose GUI *mutates* command state (the
    velocity joystick, the motion scrubber's "Start Here" button) and which
    therefore have to tell the viewer to re-step or to apply a GUI reset. This
    panel only reads ``_policy_status_for_env``, so there is nothing to notify
    and no state for ``apply_gui_reset`` to write.
    """
    self._visualization.create_gui(
      name=name,
      server=server,
      get_env_idx=get_env_idx,
    )
    self._visualization.update_status_gui(
      num_envs=self.num_envs,
      policy_status_for_env=self._policy_status_for_env,
    )

  def _policy_status_for_env(self, env_idx: int) -> tuple[float, float, bool]:
    """``(ori_error_rad, pos_error_m, within_threshold)`` for the selected env.

    Both halves are reported and the flag is the live criterion -- both halves
    again -- so the GUI cannot show "success" for a goal whose position is still
    metres away, nor show a position failure as a rotation one.
    """
    ori_error_rad = float(
      quat_error_magnitude(
        read_active_root_quat_w(self._env)[env_idx : env_idx + 1],
        self.goal_quat_w[env_idx : env_idx + 1],
      )[0].item()
    )
    pos_error_m = float(self._position_error()[env_idx].item())
    is_success = bool(
      (ori_error_rad < float(self.ori_threshold_env[env_idx]))
      and (pos_error_m < float(self.pos_threshold_env[env_idx]))
    )
    return ori_error_rad, pos_error_m, is_success

  @property
  def within_threshold(self) -> torch.Tensor:
    """Instantaneous: within **both** thresholds this step.

    ``(ori_err < ori_threshold) & (pos_err < pos_threshold)``. The thresholds are
    fixed at POISE's 10 deg / 10 mm for every stage, so this is the paper's
    criterion itself, not an approximation of it.

    **Forced to False on a goal-switch step.** It describes the goal that was
    being pursued, and by the time this is read the goal may already have been
    re-drawn -- see ``_update_command``. A reader that needs "did the object
    satisfy the goal" must not pair a True here with a ``goal_pos`` from a goal
    that was never asked about.
    """
    return self._within_threshold

  @property
  def success_achieved(self) -> torch.Tensor:
    """One-shot: True only on the step hold_counter first reaches success_hold_steps."""
    return self._success_achieved

  @property
  def goal_switched(self) -> torch.Tensor:
    """One-shot: True only on the step the goal switches."""
    return self._goal_switched

  @property
  def reward_window_timer(self) -> torch.Tensor:
    """Window timer value before goal-switch reset, for reward computation."""
    return self._reward_window_timer

  @property
  def reward_hold_counter_snapshot(self) -> torch.Tensor:
    """Hold counter for reward scaling (pre-reset snapshot). Only increments when within_threshold."""
    return self._reward_hold_counter_snapshot


@dataclass(kw_only=True)
class InHandPoseReachCommandCfg(CommandTermCfg):
  visual_mesh_name: str
  """``"<entity>/<mesh>"`` path of the ghost mesh in the compiled model.

  The goal ghost re-uses the object's own mesh entry with a scaled size, so this
  is a *rendering* detail rather than an object reference -- it names the trained
  family's mesh, which is also why it is a full path and not an entity name:
  at nine families there is one ghost and it has to pick a geometry to draw."""

  base_body_patterns: tuple[str, ...]
  """Hand bodies the object must not touch in the goal pose (the fixed base).

  Required, and threaded from the binding layer just like ``cage_escape_bodies``:
  which bodies make up "the fixed base" is a decision about the hand, and a wrong
  default would quietly change the goal distribution instead of raising. The
  *other* half of the workspace -- the box a goal centre has to land in -- takes
  no such threading, because it is a literal; see
  :data:`~...mdp.goal_sampling.GOAL_BOX_MIN_M`."""

  success_threshold: float = math.radians(10.0)
  """Orientation tolerance, radians. POISE Sec. V-A's **10 deg**, fixed.

  Was ``0.2`` rad (11.5 deg), reached by ``min(cap, success_threshold_frac * L)``
  until 2026-09-21; the derivation is gone and so is the field it read. See
  :meth:`InHandPoseReachCommand._enter_rollout` for why a *fixed* threshold is
  not the no-op the fractional form was introduced to avoid.
  """

  pos_success_threshold: float = 0.010
  """Position tolerance, metres. POISE Sec. V-A's **10 mm**, fixed.

  Was ``0.005``. The pair 0.010 m / 10 deg is the paper's own, and the two are
  its criterion *jointly* -- "within both pose tolerances". Changing either on
  its own silently redefines what the number in the log means.
  """

  success_hold_steps: int = 20
  """Consecutive within-tolerance steps before a goal counts as reached.

  POISE Sec. V-A's **N = 20**. Was 5, which at ``step_dt = 0.05`` is a quarter of
  a second -- short enough that the object passing through the tolerance on its
  way out of the hand could pay Eq. (7)'s 45. Twenty steps is a full second of
  the pose being actually held, and it is the paper's number.
  """

  goal_switch_delay: int = 2
  """Steps a reached goal is held before the next one is sampled.

  **The paper has no dwell.** POISE Sec. III: a target is reached when both
  errors stay within tolerance for the prescribed number of steps, and "A new
  target is **then** sampled without resetting the hand-object state". The
  success window is a purely mechanical concession to a read that is one step
  stale -- ``goal_completion_reward`` sees ``success_achieved`` a step late, so a
  goal retired on the success step would lose Eq. (7)'s 45 without the reward
  ever seeing it -- and 2 is the smallest value that pays it (``window_timer``
  reaches 1 on the success step itself, so a ``1`` would switch on that same
  step, and a ``0`` would switch before the success was recorded at all).

  Was 20. That is not a dwell, it is a second successful phase: the goal does not
  move, so the policy keeps collecting ``0.5 * s_t`` for 20 more steps, and a
  cycle costs ``0.5 * 40`` instead of the paper's ``0.5 * 20`` while an episode
  contains half as many goals. Both numbers move when this does -- see
  ``goal_completion_reward`` for the reward-side derivation.
  """

  goal_switch_timeout: float = 0.0
  """Seconds a goal may live before it is re-drawn, reached or not. ``0`` disables.

  **Off (``0.0``) as of 2026-09-24, for paper fidelity.** POISE Sec. III gives
  exactly one transition: "A target is reached when both errors remain within
  their tolerances for a prescribed number of control steps. A new target is
  *then* sampled without resetting the hand-object state." Nothing in the paper
  retires a target that was not reached, and Eq. (10) has no term for abandoning
  one. An expiry is an addition to the task, not a reading of it -- and it is an
  addition that changes what a rollout *is*: with it, an episode is a sequence of
  bounded attempts; without it, an episode is one attempt.

  Turning it off also puts training back on the same footing as eval and
  deployment. ``tooling/scene_builder.py`` never mirrored the timeout, precisely
  because a trial there *is* one goal. Both sides hold one goal at a time again,
  so a per-episode reach count and a per-trial success rate finally divide by the
  same thing.

  **The cost, measured -- this is the bill, not a refutation.** It was on at
  5.0 s from 2026-09-22 to 2026-09-24, and that decision rested on the ``0.0``
  run ``2026-09-22_12-25-26_PoseReach_Long`` (195 iterations): ``goal_timer``
  reached 301 of a 400-step episode, ``ori_error`` sat at 12-22 deg against a
  15 deg stage limit, ``hold_counter`` averaged 0.3-0.8 against the 20 it needs,
  the reward went flat at ~11.3 from iteration 20 onward, and the curriculum
  never advanced past 15 deg. The reading was that a goal anchored to where the
  object *was* gets chased for 300 steps while the object drifts off it, so the
  reward is computed every step against a target nobody is near, and the optimum
  under that is to stop drifting -- drops fell 85 %, ``Q_t`` rose 50 %.

  That reading still stands as a description of what no-expiry costs. What makes
  it affordable now is not a refutation of it but a plan to watch for it: the two
  diagnostics above are the ones that would show it, and if ``ori_error`` and
  ``hold_counter`` stop improving while ``goal_timer`` climbs, this is the first
  value to put back. Do not re-derive the argument from scratch -- it is here.

  The counter-argument lives in ``_update_command``: without expiry a goal the
  hand cannot reach *is* the episode, so ``goal_reach_count`` measures only the
  goals the policy could already reach, and the only gradient available is the
  increasingly hopeless alignment kernel of one stuck goal. That is a *sampling*
  consequence, not a difficulty one -- it changes how many goals an episode
  contains, never how hard any single one is -- and it is why a success count is
  only comparable across runs that share this value.

  What turning it off restores on the other side: the boundary probe (the draw at
  exactly ``L``) goes from one per 100 steps -- four in a 400-step episode -- back
  to one per episode, so ``AdaptiveGoalCurriculum``'s success-rate EMA converges
  that much more slowly, in both directions.

  When non-zero it must still clear the successful cycle (``success_hold_steps +
  goal_switch_delay`` = 22 steps = 1.1 s at ``step_dt = 0.05``); ``__init__``
  raises otherwise, and the guard is a no-op at ``0``.
  """

  min_goal_interval: float = 0.0
  max_goal_sample_attempts: int = DEFAULT_MAX_ATTEMPTS
  """Redraws per goal before an inadmissible placement is accepted anyway.

  The offsets are drawn from the *projected* anchor, so exhausting this budget
  now hands the goal to :func:`project_into_workspace` rather than straight to
  the policy -- see ``goal_redraws_exhausted_frac`` for how often, and
  ``goal_inadmissible_frac`` for what survives both repairs."""

  max_goal_projection_m: float | None = None
  """Furthest :func:`project_into_workspace` may move an anchor, in metres.

  ``None`` -- the shipped value -- means ``radius + base_margin``, which is
  per-env because the nine families differ in size. See that function for why
  the radius-relative bound is the one that is never binding on a
  non-penetrating anchor, and why a rate of ``..._cap_blocked`` above zero is a
  report rather than a tuning knob. A float overrides it for an experiment."""

  handle_axis_local: tuple[float, float, float] | None = None
  """The held object's handle direction in its **body** frame, or ``None``.

  ``None`` -- every family without a handle -- turns
  :data:`min_handle_off_wrist_z_deg` off and leaves the sampler bitwise as it
  was. Threaded from :attr:`...shape_families.ShapeFamily.handle_axis_local`
  for the same reason as ``base_body_patterns``: it is a property of the object,
  and a default here would quietly reshape the goal distribution for whichever
  family happened to be trained."""

  min_handle_off_wrist_z_deg: float = 30.0
  """Smallest angle, degrees, between the handle and the palm frame's ``z``.

  The palm frame's ``z`` runs along the fingers (see
  :data:`...goal_sampling.GOAL_BOX_MIN_M`), so this refuses goals that park the
  object's handle on -- or within this cone of -- the direction the fingers
  point. Read only when ``handle_axis_local`` is set.

  **It is a constraint on the goal, not on the grasp.** The grasp screen in
  ``hammer_lightning_constants.handle_perpendicularity_deg`` asks the same
  question about the palm *normal* for a different pose; the two are independent
  and a cache can pass one and fail the other.

  What it costs is recorded on
  :func:`...goal_sampling.sample_admissible_goal_rotation`: with the shipped
  hammer, a goal yaw near the stage limit parks the handle on the fingers, so
  most boundary-band draws are redrawn to smaller amplitudes. ``goal_handle_redraws``
  is the metric that makes that visible."""

  debug_vis: bool = False
  robot_entity_name: str = "robot"
  palm_body_pattern: str = ".*_palm_link"

  def build(self, env) -> InHandPoseReachCommand:
    return InHandPoseReachCommand(self, env)

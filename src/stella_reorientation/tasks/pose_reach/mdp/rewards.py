# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_error_magnitude

from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  read_active_root_pos_w,
  read_active_root_quat_w,
)
from stella_reorientation.tasks.pose_reach.mdp.cage import (
  CAGE_DROP_MAX_OUTSIDE_STEPS,
  read_cage_penalty_counter,
)
from stella_reorientation.tasks.pose_reach.mdp.event_impl.state import (
  get_pose_reach_event_state,
)
from stella_reorientation.utils.reward_decorators import curriculum_scaled

# ---------------------------------------------------------------------------
# POISE Eq. (3)-(10): the whole pose_reach reward
# ---------------------------------------------------------------------------
#
# Every registered term is a summand of Eq. (10)::
#
#   r_t = r^pose + r^goal + 0.05 * r^grasp - 80 * d_t
#         - 0.10 ||tau||^2 - 0.15 (tau^T qdot)^2
#
#   r^pose  -> ``pose_reach_reward``        (Eq. 3-6)
#   r^goal  -> ``goal_completion_reward``   (Eq. 7)
#   r^grasp -> Eq. 8-9, a later stage
#   d_t     -> ``CageEscapePenalty``        (``cage.py``)
#   ||tau||^2       -> ``torque_penalty``
#   (tau^T qdot)^2  -> ``power_penalty``
#
# **Two registered terms are deliberately not in Eq. (10)**: ``palm_contact_penalty``
# (-0.5 on a normalised palm-face force) and ``action_rate_penalty`` (-0.2 on the
# raw action's first-plus-second difference). Neither is waved through; both are
# argued in full at their own docstrings.
#
# ``palm_contact_penalty`` is the first non-paper term this stage registers, after a
# rewrite whose whole bound was "delete every non-paper penalty". The short version:
# the paper's own instrument for this (Eq. (8)'s ``Q_t``)
# is measured near-inert on this hand -- 0.014-0.038 over the 1250-iteration run of
# 2026-09-22, against a 0.05 registration weight -- so a policy that lets the cube
# sit on its palm pays almost nothing for it, and the task's stated goal is
# manipulation *on the fingers*.
#
# ``action_rate_penalty`` is a **restoration**, not a new exception: it was retired
# with the four below on 2026-09-21 and came back on 2026-10-15 at a different
# weight. It is the one deletion that paragraph predicted would change the
# optimisation rather than the objective, and ``Policy/mean_std`` has climbed in
# every run long enough to show it since -- to 103.9 by 2026-10-14. The reminder
# that this file's own comments are evidence, not decoration.
#
# Four terms that were in neither the paper nor Eq. (10) are gone from this file
# and from the registration: ``hand_pose`` (-0.2),
# ``tip_slide`` (-0.3), ``finger_collision`` (-1.0) and ``energy_penalty`` (never
# registered). They were inherited from ``tasks/reorient``'s MJX reward, and
# "delete every non-paper penalty" was the decision that bounds this rewrite --
# see ``build_pose_reach_rewards`` for what each one cost.
#
# Two functions here are not part of Eq. (10) and *are* registered:
#
#   ``palm_contact_penalty``  live, the exception argued above and at its own
#                           docstring; ``build_pose_reach_rewards`` registers it
#                           at ``-PALM_CONTACT_WEIGHT``.
#   ``action_rate_penalty``  live, the restoration argued above and at its own
#                           docstring; registered at ``ACTION_RATE_WEIGHT``.
#
# Four functions in this file are not part of Eq. (10) and are unregistered:
#
#   ``object_held_reward``  live -- the grasp collector's acceptance gate calls
#                           it directly, so it is not this rewrite's to remove.
#   ``joint_acc_penalty``   dead, and left with the ``reset_joint_acc_cache``
#                           event and the ``prev_joint_vel`` episode state that
#                           only it reads; retiring the three together is its
#                           own change.
#   ``joint_vel_penalty``   dead, no successor, nothing else references it.
#   ``drop_penalty_sparse`` dead, and redundant with ``cage_escape`` -- it
#                           re-read a termination term as a reward.
#
# The last three are flagged rather than deleted so that this stage's diff stays
# what the plan bounded: Eq. (10) and the terms registered beside it.

# ---------------------------------------------------------------------------
# POISE Eq. (3)-(7): the dense pose and goal rewards
# ---------------------------------------------------------------------------

_ORI_TAU_DEG = 30.0
"""Eq. (3): ``r^R = exp(-e_R / 30 deg)``. Degrees, not radians."""

#: Eq. (6)'s ladder, widest error first: ``(e_R_above_deg, alpha, sigma_mm)``.
#: Read top-down, first match wins; the last row is the open ``e_R <= 25 deg``.
_POSE_LADDER: tuple[tuple[float, float, float], ...] = (
  (45.0, 0.15, 30.0),
  (25.0, 0.40, 20.0),
  (0.0, 1.00, 15.0),
)

_POSE_COEF_R = 1.0 / 6.0
_POSE_COEF_P = 1.0 / 4.0
"""Eq. (5)'s ``1/6`` and ``1/4``.

They sum to 0.4167, **not** 1. That is the paper's own normalization and it is
left alone; a resolver who "fixes" it to 0.6 / 0.4 or 0.5 / 0.5 changes the
reward's scale by 2.4x and its force/torque trade-off not at all, which would be
a silent change dressed as a correction. The pair is registered at
:data:`DENSE_REWARD_SCALE`, so the *ratio* 1/6 : 1/4 is what survives to the
optimiser and the sum is the term's ceiling only up to that scale.
"""

_GOAL_HOLD_BONUS = 0.5
_GOAL_SUCCESS_BONUS = 45.0
"""Eq. (7): ``r^goal = 0.5 * s_t + 45 * c_t``.

The two halves differ by 90x, and that ratio is the paper's answer to "how much
is one achieved goal worth against a step spent holding". It is not tunable.

Both are *events*, and the manager computes rewards before commands
(``manager_based_rl_env.py:433`` vs ``:449``), so both are read one step stale.
See :func:`goal_completion_reward` for what that costs and why it is accepted.
"""

DENSE_REWARD_SCALE = 10.0
"""The default weight on **both** of Eq. (10)'s dense reward terms.

**What is actually registered is not this constant.** The shipped weights are
``pose_reach_config.POSE_REACH_WEIGHT`` / ``GOAL_COMPLETION_WEIGHT`` (§2 of
``config/pose_reach_config.py``); those are what ``build_pose_reach_rewards``
reads, and they currently equal this literal. Moving this one alone changes no
run -- it is kept as the paper-side number the argument below is about, and as
the value ``test_goal_pose_contract`` compares the registration against.

Eq. (10) writes ``r^pose`` and ``r^goal`` with no coefficient, so the paper's
reading is weight 1.0 -- that is what ``build_pose_reach_rewards`` shipped, and
what it was written to preserve: at 1.0 the terms *are* Eq. (5)'s 0.4167 and
Eq. (7)'s 0.5 / 45, with no hidden global constant between the paper and the
optimiser. This is a deliberate departure from that.

**What it is not.** It is not a correction of Eq. (10), and it is not a
re-derivation for this hand -- it is a chosen re-weighting of the paper's dense
pair against the paper's own penalty block, which is left at its literals
(``-80 d_t``, ``-0.10 ||tau||^2``, ``-0.15 (tau^T qdot)^2``). So the sum this
task optimises is Eq. (10) with two of its six terms multiplied by ten, and
every ratio *between* a dense term and a penalty term is ten times what the
paper specifies. Only the ratios *within* the dense pair (Eq. (5)'s 1/6 : 1/4,
Eq. (7)'s 0.5 : 45) are still the paper's.

**The two ratios that move, measured.** Both are consequences of scaling only
one side, and both are the kind of thing that should be read off a table rather
than discovered in a training curve. The ``x5`` column is kept because this
constant was 5.0 until 2026-09-24 and a run either side of that date is not
comparable on any of these rows:

=======================  =========  ==========  ==========  ====================
quantity                 paper      x5          x10         reading
=======================  =========  ==========  ==========  ====================
``r^pose`` ceiling       0.4167     2.0833      4.1667      the dense signal
one goal (Eq. (7) c_t)   45         225         450         now 5.6x one drop
one drop (``d_t``)       80         80          80          unchanged
palm tax on a maxed
  ``r^pose``             120 %      24 %        12 %        cube on the palm
=======================  =========  ==========  ==========  ====================

The last row is the one to watch. ``palm_contact`` was sized so that its
saturating charge (0.5/step) *exceeded* ``r^pose``'s whole ceiling -- a cube
parked on the palm had to be worth less than any pose, on every step, or
"give up and cradle it" becomes a local optimum (see :data:`PALM_CONTACT_WEIGHT`
and ``tests/test_palm_contact_contract.py``). At x10 the charge is still a charge
-- a cradled cube at the goal earns ``4.1667 - 0.5`` against a gripped cube's
``4.1667`` -- but it is now a 12 % tax where it was a 120 % one, i.e. it deters
proportionally ten times less.

**``PALM_CONTACT_WEIGHT`` was *not* moved with it.** The two are the pair the
paragraph above says has to move against each other, and on 2026-09-24 only this
one moved, so the tax halved for the second time without the deterrent being
re-sized. That is a live choice, not an oversight, and it is worth stating what
it would take to reverse -- at this scale the tax is ``weight / 4.1667``, so:
``PALM_CONTACT_WEIGHT = 1.0`` restores the x5 ratio (24 %), ``5.0`` restores the
paper's 120 %, and anything above ``4.1667`` is what keeps "cradling is worse
than any pose" true -- the property the original sizing was built for and the
one this scale silently dropped. If palm-cradling shows up in the success
diagnostics, start here.

The third row is the other visible one: a drop used to cost more than a goal
was worth (80 against 45), and at x10 a goal is worth five and a half drops. That
is a change in what the policy is being told matters, and it is the intended
direction -- but it is a change, not a rescaling.
"""

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def pose_reach_reward(
  env,
  command_name: str = "pose_reach_command",
) -> torch.Tensor:
  """POISE Eq. (3)-(5): the dense 6D pose reward. In ``[0, 0.4167]``.

  Two exponentials, one per axis group::

      r^R    = exp(-e_R / 30 deg)                                          (3)
      r^p    = alpha(e_R) * exp(-e_p / sigma(e_R))                         (4)
      r^pose = (1/6) * r^R + (1/4) * r^p                                   (5)

  and Eq. (6) picks ``(alpha, sigma)`` from a three-rung ladder on ``e_R``::

      e_R > 45 deg        (0.15, 30 mm)
      25 < e_R <= 45 deg  (0.40, 20 mm)
      e_R <= 25 deg       (1.00, 15 mm)

  **Why this replaces the two MJX kernels it is built from.** The old pair was a
  linear tolerance kernel per axis group -- 1.0 inside the success threshold,
  ramping to exactly 0 at a fixed margin outside it. Its failure mode is
  structural and was measured over a 1200-iteration run: everything past the
  ramp is *exactly* zero, so a policy that is far from the goal gets no gradient
  at all, and the two halves of each pair (a wide "recovery" basin and a narrow
  "precision" one) both saturate. The log showed ``*_close_bonus`` and
  ``hold_escalation`` pinned at 0.0000 for the whole run.

  An exponential has no zero. Eq. (3) at 90 deg still returns 0.050 and at 180 deg
  0.0025 -- small, but nonzero and with the correct sign of gradient everywhere,
  which is the entire reason the paper's kernel does not have the dead-band
  failure mode above. Copying the *shape* while keeping the old numbers is what
  produced a reward that was never the paper's.

  **The ladder is discontinuous and that is intended.** At ``e_R = 25 deg``
  exactly, ``r^p`` jumps from ``0.40 * exp(-e_p/20)`` to ``1.00 * exp(-e_p/15)``
  -- a factor of 2.5 at ``e_p = 0``, and the jump is upward in the direction of
  better orientation, so it rewards crossing the rung rather than punishing it.
  Eq. (6) is a step function in the paper; smoothing it would be a change, and
  the reward at the boundary is what makes the 25 deg rung worth reaching for.
  The same is true at 45 deg (0.15 -> 0.40, factor 2.7). Both rungs sit far
  outside the 10 deg success criterion, so neither is a cliff the policy can
  exploit by hovering at the edge of a *successful* pose.

  Note also what the ladder says about coupling: below 25 deg the translation
  kernel is both *bigger* (alpha 1.0) and *narrower* (sigma 15 mm) than above
  45 deg (0.15 / 30 mm). So position accuracy is only demanded once orientation
  is roughly right -- which is the paper's staging, and the reason a policy that
  is 90 deg off is not punished for being 30 mm off as well.
  """
  command = env.command_manager.get_term(command_name)
  ori_err_deg = torch.rad2deg(
    quat_error_magnitude(read_active_root_quat_w(env), command.goal_quat)
  )
  pos_err_mm = (
    torch.linalg.vector_norm(read_active_root_pos_w(env) - command.goal_pos, dim=-1)
    * 1.0e3
  )

  r_rot = torch.exp(-ori_err_deg / _ORI_TAU_DEG)

  alpha = torch.full_like(ori_err_deg, _POSE_LADDER[-1][1])
  sigma = torch.full_like(ori_err_deg, _POSE_LADDER[-1][2])
  for threshold_deg, rung_alpha, rung_sigma in reversed(_POSE_LADDER[:-1]):
    on_rung = ori_err_deg > threshold_deg
    alpha = torch.where(on_rung, torch.full_like(alpha, rung_alpha), alpha)
    sigma = torch.where(on_rung, torch.full_like(sigma, rung_sigma), sigma)

  r_pos = alpha * torch.exp(-pos_err_mm / sigma)
  return _POSE_COEF_R * r_rot + _POSE_COEF_P * r_pos


def goal_completion_reward(
  env,
  command_name: str = "pose_reach_command",
  max_outside_steps: int = CAGE_DROP_MAX_OUTSIDE_STEPS,
) -> torch.Tensor:
  """POISE Eq. (7): ``r^goal = 0.5 * s_t + 45 * c_t``.

  ``s_t`` is 1 while the object is **retained and within both pose tolerances**.
  The paper's word is "retained", and it is load-bearing: the pose tolerances
  alone do not imply the hand still has the object, and a goal anchored to the
  palm is reachable by a pose the object can drift through on its way out. The
  retained half is read from the shared cage counter -- see
  :data:`CAGE_DROP_MAX_OUTSIDE_STEPS`, which is the same number ``cage_drop``
  terminates on, so "rewarded as held" and "episode ended by a drop" partition
  the steps exactly.

  ``c_t`` is one *achieved goal*, read from ``command.success_achieved`` (the
  one-shot flag on the step the hold counter reaches ``success_hold_steps``).
  Paying 45 once per goal rather than ramping is the paper's choice: the ramp it
  replaces (``hold_escalation``) paid up to 11.4 * 20 = 228 per cycle against
  this term's 45, so the old reward was five times more interested in *staying*
  in the window than in *reaching* the goal.

  **Read one step stale, and accepted.** ``reward_manager.compute()`` runs before
  ``command_manager.compute()`` (``manager_based_rl_env.py:433`` vs ``:449``), so
  the flags read here describe the previous step. For ``s_t`` that is a
  half-step of latency on a predicate that already requires 20 consecutive steps;
  for ``c_t`` it moves the 45 by one step. Fixing it would mean reordering the
  managers' compute, which would move every other term's staleness too -- and it
  is the reason ``goal_switch_delay`` is 2 rather than 0: the 45 has to survive
  the step on which the command term retires the goal.

  What is *not* accepted is the goal-switch step, where the command term
  re-draws the goal at the end of its own ``compute``: the flags would then
  describe the old goal while ``goal_pos`` describes the new one. The command
  term clears both flags on a switch (see ``InHandPoseReachCommand._update_command``),
  so this term pays nothing on that step rather than paying the old goal's verdict
  against the new goal's pose.
  """
  command = env.command_manager.get_term(command_name)
  counter = read_cage_penalty_counter(env)
  if counter is None:
    retained = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  else:
    retained = counter < int(max_outside_steps)

  settled = command.within_threshold & retained
  achieved = command.success_achieved
  return (
    _GOAL_HOLD_BONUS * settled.float() + _GOAL_SUCCESS_BONUS * achieved.float()
  )


@curriculum_scaled
def joint_vel_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  max_velocity: float = 5.0,
  vel_tolerance: float = 1.0,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  """Normalized squared joint velocity penalty.

  Matches MJX: sum((vel / (max_velocity - tolerance))^2).
  """
  del curriculum_term, curriculum_min
  robot: Entity = env.scene[asset_cfg.name]
  denom = max(max_velocity - vel_tolerance, 1e-6)
  vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(vel / denom), dim=-1)


#: Eq. (10)'s two effort coefficients: ``- 0.10 ||tau||^2 - 0.15 (tau^T qdot)^2``.
#:
#: They are the paper's literals and are **not** re-derived to this hand, but the
#: choice was measured rather than assumed, because the natural instinct on
#: reading them is that they are far too small to matter. So was the instinct
#: that the old weight could simply be converted. ``scripts/probe_effort_budget.py``
#: steps the real scene (CPU MuJoCo, no policy, ``tooling/scene_builder.py``) and
#: reads the per-step tax against the per-step budget ``r^pose + 0.5 s_t``:
#:
#: ===================  =========  =============  =============  =============
#: regime               old -24    paper -0.10    paper -0.15    budget
#: ===================  =========  =============  =============  =============
#: holding still        14.4 %     0.005 %        ~0             0.92
#: posture offset 0.3   437 %      0.07 %         ~0             0.92
#: chatter +-0.3        84 %       0.02 %         0.01 %         0.92
#: chatter +-0.6        230 %      0.06 %         0.58 %         0.92
#: ===================  =========  =============  =============  =============
#:
#: Two things follow, and both are the *reason* for the literal coefficients:
#:
#: 1. The old ``-24`` on the normalised ``sum((tau/tau_max)^2)`` was not a torque
#:    penalty at all -- it charged 14.4 % of the budget for the hand merely
#:    *holding the object still*, which is the behaviour the paper's pose reward
#:    is asking for. That is the same pathology that got ``-24`` rejected in
#:    tip_spin, and it is a property of the normalised form, so scaling ``-24``
#:    down to match ``sum(tau^2)``'s magnitude would have transplanted it. The
#:    form has to change with the weight, not instead of it.
#: 2. The paper's coefficients on *this* hand are near-inert: at most 0.07 % and
#:    0.58 % of the budget. That is not a bug to be corrected by raising them --
#:    ``(tau^T qdot)^2`` spans six decades between holding and chattering, so
#:    there is no middle setting, and any weight large enough to bite while
#:    holding is one that dominates while moving. A small, measured, inert tax is
#:    what the paper specifies; the alternatives are larger and worse.
#:
#: **These two are not what gets registered.** The shipped weights are
#: ``pose_reach_config.TORQUE_WEIGHT`` / ``POWER_WEIGHT`` (§2), currently equal to
#: ``-0.10`` / ``-0.15``; ``test_effort_terms_contract`` compares the registered
#: values against these literals, so a config edit that departs from the paper
#: fails there rather than moving the run silently.
PAPER_TORQUE_WEIGHT = 0.10
PAPER_POWER_WEIGHT = 0.15


def torque_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Eq. (10)'s ``||tau||^2``: the raw squared joint torque, in ``(N m)^2``.

  **Raw, not normalised.** What this replaces was ``sum((tau / tau_max)^2)`` --
  dimensionless, per-joint, and weighted by each actuator's own strength. The
  paper's ``||tau||^2`` is neither. The two are not rescalings of one another:
  the normalised form asks the *strong* fingers to work proportionally harder
  for the same tax, and the raw form does not, so the change alters how the
  effort is distributed across the hand and not only how much of it is charged.
  That is why the weight had to be re-measured rather than converted -- see
  :data:`PAPER_TORQUE_WEIGHT`.

  ``qfrc_actuator``, not ``actuator_force``: it is the actuator output already
  mapped into joint space (gear applied, gravity compensation folded in if the
  asset enables it), so it is the paper's joint torque and it shares
  ``joint_v_adr`` with ``joint_vel`` -- the two slices are element-aligned by
  construction, with no actuator-to-joint pairing to get wrong. mjlab's own
  ``electrical_power_cost`` reads the pair the same way.
  """
  robot: Entity = env.scene[asset_cfg.name]
  torque = robot.data.qfrc_actuator[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(torque), dim=-1)


def power_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Eq. (10)'s ``(tau^T qdot)^2``: squared instantaneous mechanical power.

  The inner product is *signed* and that is the point of the term: it is the
  rate at which the hand does work on the world, so it is near zero whenever the
  hand holds a posture -- including a posture it is straining to hold, which a
  torque penalty charges for -- and grows when the hand actually moves the
  object. It is the paper's complement to ``||tau||^2``: torque prices the effort
  of holding, power prices the effort of doing.

  Squared after the sum, not summed after squaring. ``(tau . qdot)^2`` cancels
  the sign of the power and nothing else; summing per-joint squares first would
  be a different quantity, one that charges a posture held against gravity.
  """
  robot: Entity = env.scene[asset_cfg.name]
  torque = robot.data.qfrc_actuator[:, asset_cfg.joint_ids]
  joint_vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  if torque.shape != joint_vel.shape:
    raise ValueError(
      f"torque {tuple(torque.shape)} and joint_vel {tuple(joint_vel.shape)} "
      "differ; the power term needs them element-aligned"
    )
  return torch.square(torch.sum(torque * joint_vel, dim=-1))


# ---------------------------------------------------------------------------
# The exploration tax: in neither Eq. (10) nor the paper, and load-bearing
# ---------------------------------------------------------------------------


def action_rate_penalty(env, jerk_scale: float = 1.0) -> torch.Tensor:
  """First- plus second-order difference of the **raw** policy action.

  ``sum_j (a_j - a_prev_j)^2 + jerk_scale * sum_j (a_j - 2 a_prev_j +
  a_prev_prev_j)^2``, summed over action dimensions. Returns ``[B]``.

  **Reads ``action_manager.action``, not the action term's output**, and that is
  the whole point of the term rather than an implementation detail. The manager
  stores the sampler's draw before ``JointPositionOffsetEMAAction`` applies its
  scale, offset, EMA or clamp, so what is measured here is exploration itself --
  including the part the EMA would have smoothed away and the part the clamp would
  have flattened. See the weight constant for why the unclamped array is what makes
  this a working governor.

  **Deleted 2026-09-21, restored 2026-10-15, at a different weight and for a
  different reason.** It arrived from ``tasks/reorient``'s MJX reward as a
  smoothness penalty and left with ``hand_pose``, ``tip_slide`` and
  ``finger_collision`` under "delete every non-paper penalty".
  ``build_pose_reach_rewards`` flagged it at the time as the one deletion that
  changes the *optimisation* rather than the *objective*: under the sampler's iid
  noise ``E[(a - a_prev)^2] = 2 sigma^2`` and ``E[(a - 2a_prev + a_prev_prev)^2] =
  6 sigma^2``, so three quarters of the tax was a levy on exploration, and removing
  it *releases* ``sigma`` rather than merely lifting a penalty.

  **The prediction held, and for three weeks nobody could see it.** Every run long
  enough to show the drift since then has had ``Policy/mean_std`` climb and never
  come back: 0.385 (09-22, 2881 iters) -> 0.571 (09-24) -> 1.169 (10-04) -> 4.233
  (10-09) -> 7.535 (10-10) -> 14.288 (10-13) -> **103.948** (10-14, 2747 iters) --
  with ``entropy_coef`` 0.001 pushing the other way the entire time. The runs that
  look calm are the ones that were stopped early (0.635 at iteration 514, 0.854 at
  657); reading those as a baseline is what made the first diagnosis of this look
  like one bad run. At sigma 103 the policy is uniform noise on all 21 joints and
  still scores ``Mean reward`` 125, because nearly all of that reward is collected
  passively from the grasp cache's reset state.

  **Why not an upper clamp on ``log_std``.** ``rsl_rl`` clamps only ``min_std``
  (``algorithms/ppo.py``), so a ``max_std`` would be three lines. It is the wrong
  fix: a clamp removes the symptom without supplying a restoring force, so sigma
  parks against the ceiling and stays -- permanently +/-0.5 rad of joint noise.
  What is missing is a force, and this term is one that does not saturate, because
  the array it reads has not been clamped yet.
  """
  action = env.action_manager.action
  prev = env.action_manager.prev_action
  prev_prev = env.action_manager.prev_prev_action
  if not (action.shape == prev.shape == prev_prev.shape):
    raise ValueError(
      f"action history shapes {tuple(action.shape)}, {tuple(prev.shape)} and "
      f"{tuple(prev_prev.shape)} differ; the differences are element-aligned"
    )
  first_order = torch.sum(torch.square(action - prev), dim=-1)
  second_order = torch.sum(torch.square(action - 2.0 * prev + prev_prev), dim=-1)
  return first_order + jerk_scale * second_order


# ---------------------------------------------------------------------------
# The palm-contact penalty: this task's own term, *not* Eq. (10)
# ---------------------------------------------------------------------------

PALM_CONTACT_WEIGHT = 0.5
"""``-0.5`` per control step on ``min(||F_palm|| / F_ref, 1)`` -- not a paper number.

**The registered weight is ``pose_reach_config.PALM_CONTACT_WEIGHT`` (-0.5, §2)**,
not this constant: this one is the positive magnitude the argument below is about,
and the value ``test_palm_contact_contract`` compares against the registration.

**Why this exists, and why it is not Eq. (8).** POISE closes the palm-support
loophole with Eq. (8)'s ``Q_t``: a contact set that cannot resist a wrench in both
directions scores low, and a cube lolling on a static palm cannot. That is the
*structural* instrument and it is the right one, but two things make it unusable
as the sole answer today:

1. It is not registered yet (``r^grasp`` is the 0.05 summand still to land), and
2. its measured value on this task is **0.014-0.038** over the 1250-iteration run
   of 2026-09-22. Even at the paper's 0.05 weight that is a 0.0007-0.0019 term --
   three orders of magnitude below ``r^pose``'s 0.42 ceiling. A policy whose best
   response to "the cube fell onto your palm" is to leave it there would not feel
   it at all.

So this term is a counterweight, and it is honest about being one. It prices the
one physical event the task wants to forbid -- the object's weight being carried by
the palm face -- directly, so the penalty is felt at the moment it happens rather
than inferred from a wrench margin.

**The form is proportional, and the proportionality is to the trained object's own
weight.** ``F_ref`` defaults to the shipped hammer's weight (``0.066 kg * 9.81`` =
``0.64746 N``), so "the palm is carrying the whole hammer" is exactly 1.0 and the
penalty
saturates there. Below that it is linear, which is what keeps a graze cheap: a
0.1 N brush pays **0.077** (``0.5 * 0.1 / 0.64746``, and the arithmetic is spelled
out here because the figure moves with ``F_ref``) rather than the flat 0.5 a binary
contact test would charge.
That matters because the fingers must still be able to *touch* the palm-side of
the workspace while reorienting; what is forbidden is resting on it, not
approaching it.

**Clamped, so it cannot run away.** ``min(..., 1)`` bounds the term at 0.5 per
step -- larger than ``r^pose``'s whole 0.4167 ceiling, and 1/91st of Eq. (7)'s
45-point success bonus. It is therefore strong enough that a palm-supported
episode cannot be the better arm of any trade, and too small to buy a policy a
reason to abandon a goal it is about to reach.

**What it does *not* do.** It does not change what counts as held:
``object_held_reward`` still calls a palm-supported cube a grasped one, because
the collector's acceptance gate and the episode-termination machinery are built on
that predicate. The palm penalty is a price, not a redefinition. Read together
with the reset distribution -- the grasp cache ``G`` -- that is the load-bearing
pair: pricing palm contact while every episode *starts* on the palm pays a
constant tax for the initial state instead of teaching anything (the failure that
retired ``palm_detach_reward``; see :func:`object_held_reward`). The cache has to
stop containing palm-cradled rows for this term to mean what it says, which is why
``_grasp_gate`` grew a matching condition in the same change -- a palm *force*
ceiling then, and since 2026-09-24 a geometric one (the cube's centre must sit at
``min_palm_frame_x`` or further along the palm normal). The gate no longer reads
this term's reference force at all; what the two still share is the intent, that a
cache row is not born paying this tax.
"""

DEFAULT_PALM_FORCE_REF_N = 0.066 * 9.81
"""The **trained object**'s weight in newtons (``0.64746``) -- a 66 g hammer today.

This literal is the one number here that has to follow the task's object, so it is
named after the object and not after its role: it was a 50 g cube's weight
(``0.4905``) until the hammer replaced the cube as ``TRAINED_FAMILY``, then a 24 g
hammer's (``0.23544``) until that hammer was itself replaced by the plastic one,
which has since gone 200 mm -> 239.6 mm -> the 215 mm hex-shaft hammer of
2026-10-12 and 100 g -> 50 g, and then to the 172 mm ``画个锤子 v2`` of 2026-10-14
and 50 g -> 66 g. A mass re-tune that moved one of those without the
other is exactly what
``test_the_registered_reference_is_one_cube_weight_computed_not_hardcoded`` exists
to catch.

Written as the product rather than as ``0.981`` so it equals what the binding
computes to the last bit: a rounded default would make a probe calling the
function bare charge 0.1% differently from training, which is small but is exactly
the kind of divergence a reader would never think to check.

The binding passes the value computed from the grasp constants instead of relying
on this default, so a mass re-tune in ``pose_editor`` carries through to the
penalty's scale rather than silently re-scaling it. This default is what the
function is worth when called bare -- from a test, or from a probe -- and
``0.066`` is ``gaiapro_constants._FALLBACK_BY_FAMILY["hammer"]["mass_kg"]``, i.e.
the npy's ``mass_kg`` column for the trained family.
"""

_DEFAULT_PALM_SENSOR_CFG = SceneEntityCfg("palm_object_contact")


def palm_contact_penalty(
  env,
  sensor_cfg: SceneEntityCfg = _DEFAULT_PALM_SENSOR_CFG,
  force_ref_n: float = DEFAULT_PALM_FORCE_REF_N,
) -> torch.Tensor:
  """``min(||F_palm|| / F_ref, 1)``: the palm cube-carrying force, normalised.

  Reads ``palm_object_contact`` -- a ``netforce`` sensor whose primary is the
  regex ``.*_palm_link`` and whose secondary is the object body, so ``data.force``
  is ``[B, N, 3]`` and ``||.||`` summed over the ``N`` slots is the total contact
  force between the **palm face** and the cube, in newtons.

  **The palm face specifically, not "the palm side of the hand".** The obvious
  sensor to reach for is ``palm_object_found``, and it is the wrong one: its
  primary is ``proximal_object_contact_bodies`` = ``.*_palm_link`` *plus* every
  finger's ``link_1``/``link_2``, so it reports the proximal phalanges too. A cube
  pinched between the fingertips and the finger roots is a *good* grasp under this
  task's intent and must not be charged; only the palm face is. ``netforce`` also
  means a contact that pushes and one that pulls cancel -- for a cube resting on a
  palm they do not, and the alternative reductions each lose something this term
  needs (``maxforce`` one slot per contact, ``none`` an unspecified order).

  ``sum`` over the slot axis rather than ``amax``: the regex resolves to a single
  body today (``right_palm_link``), so the two agree, and if the hand's asset ever
  grows a second palm body the sum is the total force on the palm -- which is what
  the penalty means. ``object_held_reward`` sums its primaries for the same reason.

  Returns ``[B]``, zero when the sensor reports no contacts (``force`` is ``None``
  only before the first sensor update) or when nothing touches the palm.
  """
  sensor: ContactSensor = env.scene[sensor_cfg.name]
  force = sensor.data.force
  if force is None:
    return torch.zeros(env.num_envs, device=env.device)
  force_n = torch.linalg.vector_norm(force, dim=-1).sum(dim=-1)
  return torch.clamp(force_n / float(force_ref_n), max=1.0)


@curriculum_scaled
def joint_acc_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  denom: float = 4.0,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  """Joint acceleration penalty: Σ((vel_t - vel_{t-1}) / denom)².

  Penalizes joint jerk/vibration. Requires reset_joint_acc_cache event
  to clear shared previous-joint-velocity state on episode reset.
  """
  del curriculum_term, curriculum_min
  robot: Entity = env.scene[asset_cfg.name]
  vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  state = get_pose_reach_event_state(env)

  if state.prev_joint_vel is None:
    state.prev_joint_vel = vel.clone()
    return torch.zeros(env.num_envs, device=env.device)

  acc = (vel - state.prev_joint_vel) / max(denom, 1e-6)
  state.prev_joint_vel = vel.clone()
  return torch.sum(torch.square(acc), dim=-1)


def object_held_reward(
  env,
  palm_sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_found"),
  distal_sensor_cfg: SceneEntityCfg = SceneEntityCfg("distal_finger_object_found"),
) -> torch.Tensor:
  """Dense reward for the cube being held by the hand -- palm support counts.

  Returns 1.0 per env iff the cube is in contact with the palm/proximal bodies
  OR with the distal phalanges of any finger. Returns 0.0 only when nothing on
  the hand is touching it, i.e. the cube is loose in the scene.

  This replaces reorient's ``palm_detach_reward``, which rewarded the cube being
  *clear of the palm* and held on the fingertips. That definition does not fit
  this task: pose_reach starts from a grasp whose cube rests on the palm (a
  packaged grasp measured at 99.5% palm contact over a 5 s hold), so the old
  criterion was pinned at 0 for the configuration the policy is initialised in
  and did nothing but push it to lift the cube out of the pose it starts in.
  A cube supported by the palm and caged by the fingers is a grasp here, so the
  term asks only that the hand keep hold of it -- the same job it always had,
  without prescribing which part of the hand does the holding.

  .. note::
    Both sensors are summed over **all** primaries. ``found`` is
    ``[B, n_primaries * num_slots]`` and ``num_slots`` counts slots *per
    primary*, so ``found[:, 0]`` reads only the first body in the model's body
    order -- for ``distal_finger_object_found`` on GaiaPro that is
    ``right_thumb_link_3``, not "the distal phalanges of any finger" (11
    primaries resolve; measured disagreement with the sum on 100/100 steps).
    ``tip_spin/mdp/rewards.py`` documents this defect and routes around it with
    its own variant; this is the pose_reach fix.

  Uses the binary ``found`` field rather than a force threshold so it remains
  correct for light cubes (the 43 mm cube weighs ~0.49 N, below typical force
  thresholds).
  """
  palm_sensor: ContactSensor = env.scene[palm_sensor_cfg.name]
  distal_sensor: ContactSensor = env.scene[distal_sensor_cfg.name]
  if palm_sensor.data.found is None or distal_sensor.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  palm_touching = palm_sensor.data.found.sum(dim=-1) > 0
  distal_touching = distal_sensor.data.found.sum(dim=-1) > 0
  return (palm_touching | distal_touching).float()


def drop_penalty_sparse(
  env,
  term_name: str = "cube_drop",
) -> torch.Tensor:
  """Penalty when the referenced termination term triggers."""
  return env.termination_manager.get_term(term_name).float()

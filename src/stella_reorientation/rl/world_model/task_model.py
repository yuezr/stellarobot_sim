# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The stateful part of the MDP, as pure tensor recurrences.

Imagination cannot borrow these from the real env, because their inputs are
synthetic there: a goal is drawn rather than observed, the action is produced by
the actor rather than by a script, and nothing has stepped physics. Everything
*stateless* stays in ``mdp/`` and runs unchanged on predicted state through
``imagination_env``; this module is the complement.

Each model is a recurrence whose constants come from :mod:`task_spec` -- that is
the whole point of probing -- and each is checked against the parity oracle in
``tests/test_task_model.py``. For all but one of them the check is exact
equality: the action pipeline was recovered to ``worst err 0.000e+00`` over
12 800 rows, the cage counter is integer-valued, and the command state machine is
counters and booleans, so a tolerance there would only hide a semantic mistake.
:class:`TorqueModel` is the exception and says so in its own docstring -- the
simulator computes that one inside a fused Warp kernel, so equality is not
available to anyone.

Three conventions that are easy to get wrong and are therefore named here:

``sentinel`` -- ``episode_length`` passed to :meth:`ActionModel.step` is the
value ``process_action`` sees, i.e. **before** the step's increment. mjlab
increments ``episode_length_buf`` after the decimation loop
(``manager_based_rl_env.py:424``), so at control step *t* of a fresh episode it
is *t*, and there are exactly ``ceil(warmup_time_s / step_dt)`` warmup steps.

``consumed action`` -- the action a step consumed is the **post**-step one. It
looks like the wrong tensor to replay from, but ``ActionManager.reset`` zeroes
its ``_action`` buffer, so ``pre/action`` is 0 on the step after a reset while
``post/action`` -- written by ``process_action`` -- is what the term actually
saw. Replaying ``pre/action`` diverged on every step that followed a reset.

``pre-update read`` -- ``CageModel.step`` returns the drop indicator computed
from the counter **before** this step's update, because terminations run before
rewards (``manager_based_rl_env.py:429`` vs ``:433``) and the counter is only
advanced inside the reward term. See ``mdp/cage.py:drop_indicator``.
"""

from __future__ import annotations

import torch

from stella_reorientation.rl.world_model.rotations import (
  quat_apply_inverse,
  quat_error_magnitude,
)
from stella_reorientation.rl.world_model.task_spec import (
  ActionSpec,
  ActuatorGains,
  ActuatorSpec,
  CageSpec,
  CommandSpec,
  EpisodeSpec,
)

#: Measured agreement between :class:`TorqueModel` and ``qfrc_actuator``,
#: in N m. One to two float32 ulp on forces of order 0.4 N m: the simulator
#: evaluates the same affine law inside a Warp kernel that fuses the
#: multiply-add, and no ordering of the eager expression reproduces that.
TORQUE_TOLERANCE = 1e-6


def _to(device, value):
  """Move a spec value to ``device``; pass non-tensors (e.g. ``None``) through."""
  return value.to(device) if isinstance(value, torch.Tensor) else value


class EpisodeModel:
  """The episode clock, and the terminations that read it.

  ``episode_length_buf`` is one integer with three consumers and an ordering
  that is easy to get backwards. ``process_action`` reads it **before** the
  increment (which is what makes the warmup last ``ceil(0.4 / 0.05) = 8`` steps
  rather than 7); the increment happens once per control step
  (``manager_based_rl_env.py:424``); the terminations read it **after**. So a
  caller must ask for the pre-increment value for :class:`ActionModel` and only
  then :meth:`advance`.

  ``time_out`` is the whole of the truncation set: ``episode_length_buf >=
  max_episode_length``. The remaining registered term, ``nan_detection``, is a
  survival net for a simulator failure and has no meaning against a predicted
  state -- in imagination the state is finite by construction, so it is a data
  filter on the recording, not a recurrence to model.
  """

  def __init__(self, spec: EpisodeSpec, num_envs: int, device=None):
    self._spec = spec
    self.num_envs = num_envs
    self._device = device or "cpu"
    self.length = torch.zeros(num_envs, dtype=torch.long, device=self._device)

  def reset(self, env_ids: torch.Tensor, length: torch.Tensor | None = None) -> None:
    """Zero the clock (``env.reset`` does not carry it over)."""
    self.length[env_ids] = 0 if length is None else length.to(self._device).long()

  def advance(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Apply the once-per-step increment; returns the new value."""
    if env_ids is None:
      self.length += 1
    else:
      self.length[env_ids] += 1
    return self.length

  def time_out(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """``mdp.time_out`` on the *current* (post-increment) counter."""
    limit = int(self._spec.max_episode_length)
    if env_ids is None:
      return self.length >= limit
    return self.length[env_ids] >= limit


class ActionModel:
  """``JointPositionOffsetEMAAction.process_actions``, without the env.

  The order of operations is the term's, not a plausible rearrangement of it:
  clamp the action to ``[-1, 1]``, add to the reference and scale, clamp to the
  soft joint limits, EMA toward the previous *processed* target, optionally
  rate-limit, then override with the warmup hold. Each of those is observable
  in the parity dump, and each was wrong in at least one of the four candidate
  models that preceded this one.
  """

  def __init__(self, spec: ActionSpec, num_envs: int, device=None):
    self._spec = spec
    self.num_envs = num_envs
    self.num_targets = spec.num_targets
    self._step_dt = None  # set by bind_episode()
    self._device = device or spec.default_joint_pos.device

    self.action_scale = _to(self._device, spec.action_scale)
    self.ema_alpha = _to(self._device, spec.ema_alpha)
    self.max_target_delta = _to(self._device, spec.max_target_delta)
    self.default_joint_pos = _to(self._device, spec.default_joint_pos)
    self.lower_limits = _to(self._device, spec.lower_limits)
    self.upper_limits = _to(self._device, spec.upper_limits)
    self._target_ids = torch.tensor(
      spec.target_joint_ids, dtype=torch.long, device=self._device
    )
    self.prev_target = self.default_joint_pos.expand(num_envs, -1).clone()
    self.warmup_target = self.prev_target.clone()

  def bind_episode(self, step_dt: float) -> None:
    self._step_dt = float(step_dt)

  def reset(self, env_ids: torch.Tensor, joint_pos: torch.Tensor) -> None:
    """Adopt the joints actually present at reset as the warmup hold target.

    ``joint_pos`` is ``(R, num_joints)`` in the entity's joint order, which is
    the order ``target_joint_ids`` indexes.
    """
    warm = joint_pos[:, self._target_ids]
    self.warmup_target[env_ids] = warm
    self.prev_target[env_ids] = warm

  def step(
    self, actions: torch.Tensor, episode_length: torch.Tensor
  ) -> torch.Tensor:
    """Return the processed (PD target) joints for this control step.

    ``episode_length`` is the pre-increment buffer value, shape ``(num_envs,)``.
    """
    if self._step_dt is None:
      raise RuntimeError("call bind_episode(step_dt) before step()")
    reference = self.warmup_target if self._spec.reset_reference else (
      self.default_joint_pos.expand_as(self.prev_target)
    )
    raw = reference + actions.clamp(-1.0, 1.0) * self.action_scale
    raw = raw.clamp(self.lower_limits, self.upper_limits)

    smoothed = self.ema_alpha * raw + (1.0 - self.ema_alpha) * self.prev_target
    if self.max_target_delta is not None:
      delta = (smoothed - self.prev_target).clamp(
        -self.max_target_delta, self.max_target_delta
      )
      smoothed = self.prev_target + delta

    in_warmup = (
      episode_length.to(self._device) * self._step_dt < self._spec.warmup_time_s
    ).unsqueeze(-1)
    processed = torch.where(in_warmup, self.warmup_target, smoothed)
    self.prev_target = processed.clone()
    return processed


class TorqueModel:
  """``qfrc_actuator``: the affine actuator law MuJoCo runs, and its clamps.

  Two clamps, in this order, and both matter. ``ctrl`` is clipped to
  ``ctrlrange`` before the law -- ``mj_step`` clamps the control vector at the
  top of every substep, so a target outside the range is silently the range
  bound, not a larger force. Then the resulting scalar force is clipped to
  ``forcerange`` per actuator, which is also how the task's ``actuator_limit``
  metric is defined.

  ``ctrl`` is **not** the action term's output. ``JointPositionAction``
  implements the policy's command against the *measured* joint angle, so
  ``apply_actions`` writes ``ctrl = processed_action - encoder_bias`` before the
  actuator ever sees it (mjlab ``envs/mdp/actions/actions.py``). Feeding the
  processed target straight into the law leaves a residual of
  ``gain0 * encoder_bias``: a per-``(env, joint)`` constant, measured at up to
  8.8e-3 N m on the parity recording. Being constant is what makes it dangerous
  -- it shifts every force for a whole episode, so a per-step mean error looks
  like float noise while the ``torque`` reward is wrong by a few percent
  throughout. Hence the two-method split: :meth:`step` takes what the action
  term actually produces and performs the conversion, :meth:`force_from_ctrl`
  is the raw law for the simulator's own ``ctrl``.

  The coefficients are per env (``pd_gains`` and ``encoder_bias`` are startup
  domain-randomisation events), so they are an argument, not part of the spec.
  In imagination they are a slice of the startup context -- the world model has
  to know them, because the same ``(q, qd, action)`` produces a different torque
  in a different environment.

  The result agrees with the simulator to :data:`TORQUE_TOLERANCE`, not
  bit-exactly: ``qfrc_actuator`` is computed inside a Warp kernel that fuses the
  multiply-add, so the last bits differ by construction no matter how the
  expression is written. That is a measured bound, not a hope; see
  ``tests/test_task_model.py``.
  """

  def __init__(
    self,
    spec: ActuatorSpec,
    gains: ActuatorGains,
    num_envs: int | None = None,
    device=None,
  ):
    self._spec = spec
    self._device = device or gains.gain0.device
    native = gains.gain0.shape[0]
    self.num_envs = int(num_envs if num_envs is not None else native)

    def per_env(value: torch.Tensor) -> torch.Tensor:
      value = value.detach().float().to(self._device)
      if value.shape[0] == 1 and self.num_envs != 1:
        value = value.expand(self.num_envs, -1)
      if value.shape[0] != self.num_envs:
        raise ValueError(
          f"{value.shape[0]} rows of actuator gains for {self.num_envs} envs; "
          "the gains are per env and cannot be broadcast across a mismatch."
        )
      return value.contiguous()

    self.gain0 = per_env(gains.gain0)
    self.bias1 = per_env(gains.bias1)
    self.bias2 = per_env(gains.bias2)
    self.encoder_bias = per_env(gains.encoder_bias)
    self.force_min = per_env(spec.force_min)
    self.force_max = per_env(spec.force_max)
    self.ctrl_min = per_env(spec.ctrl_min)
    self.ctrl_max = per_env(spec.ctrl_max)
    self.gear = per_env(spec.gear)
    self.bias0 = per_env(spec.bias0)

  def step(
    self,
    processed_action: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> torch.Tensor:
    """Actuator force for the action term's ``(num_envs, num_actuators)`` target.

    The conversion here is mjlab's ``apply_actions``, transcribed: the encoder
    bias is subtracted, then the result is what the actuator is driven with.
    """
    ctrl = processed_action.to(self._device) - self.encoder_bias
    return self.force_from_ctrl(ctrl, joint_pos, joint_vel)

  def force_from_ctrl(
    self, ctrl: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor
  ) -> torch.Tensor:
    """The raw MuJoCo law, for a ``ctrl`` vector already in actuator space."""
    target = ctrl.to(self._device).clamp(self.ctrl_min, self.ctrl_max)
    force = (
      self.gain0 * target
      + self.bias0
      + self.bias1 * joint_pos.to(self._device)
      + self.bias2 * joint_vel.to(self._device)
    )
    return force.clamp(self.force_min, self.force_max) * self.gear


class CageModel:
  """The palm-frame AABB cage, its penalty counter and the drop indicator.

  The geometry is ``mdp/cage.py``'s, transcribed rather than approximated --
  including the asymmetric top margin (``margin`` below and around, but
  ``z_upper_margin`` above), which is a deliberate allowance for the object
  sitting proud of the palm.
  """

  def __init__(self, spec: CageSpec, num_envs: int, device=None):
    self._spec = spec
    self.num_envs = num_envs
    self._device = device or "cpu"
    self.body_ids = torch.tensor(
      spec.body_ids, dtype=torch.long, device=self._device
    )
    self.counter = torch.zeros(num_envs, device=self._device)

  def reset(self, env_ids: torch.Tensor) -> None:
    self.counter[env_ids] = 0.0

  def escape_distance(
    self, obj_pos_w: torch.Tensor, hand_pose_w: torch.Tensor
  ) -> torch.Tensor:
    """Sum of per-axis overshoots outside the hand AABB, in the palm frame.

    ``hand_pose_w`` is ``(num_envs, num_cage_bodies, 7)`` in ``body_ids`` order,
    whose first entry is the palm -- the same slice the reward reads.
    """
    margin = self._spec.margin
    palm_pos = hand_pose_w[:, 0, :3]
    palm_quat = hand_pose_w[:, 0, 3:7]

    hand_rel = hand_pose_w[:, :, :3] - palm_pos.unsqueeze(1)
    palm_quat_b = palm_quat.unsqueeze(1).expand(-1, hand_rel.shape[1], -1)
    hand_in_palm = quat_apply_inverse(palm_quat_b, hand_rel)
    cube_in_palm = quat_apply_inverse(palm_quat, obj_pos_w - palm_pos)

    xy_min = hand_in_palm[:, :, :2].min(dim=1).values - margin
    xy_max = hand_in_palm[:, :, :2].max(dim=1).values + margin
    z_min = hand_in_palm[:, :, 2].min(dim=1).values - margin
    z_max = hand_in_palm[:, :, 2].max(dim=1).values + self._spec.z_upper_margin

    cx, cy, cz = cube_in_palm[:, 0], cube_in_palm[:, 1], cube_in_palm[:, 2]
    dx = torch.relu(xy_min[:, 0] - cx) + torch.relu(cx - xy_max[:, 0])
    dy = torch.relu(xy_min[:, 1] - cy) + torch.relu(cy - xy_max[:, 1])
    dz = torch.relu(z_min - cz) + torch.relu(cz - z_max)
    return dx + dy + dz

  def step(
    self, obj_pos_w: torch.Tensor, hand_pose_w: torch.Tensor
  ) -> torch.Tensor:
    """Advance the counter one step and return this step's drop indicator.

    The returned flag is computed from the **pre-update** counter, which is what
    makes it the same boolean as the ``cage_drop`` termination on the same step.
    The counter itself is updated here, so the next step's termination and this
    model's next ``step`` agree by construction.
    """
    outside = self.escape_distance(obj_pos_w, hand_pose_w) > 0
    prev = self.counter
    updated = torch.where(
      outside, prev + 1.0, (prev - self._spec.counter_decay_rate).clamp(min=0)
    ).clamp(max=self._spec.counter_max)
    self.counter = updated
    return self.drop_indicator(prev)

  def drop_indicator(self, counter: torch.Tensor) -> torch.Tensor:
    return (counter >= max(int(self._spec.max_outside_steps), 1)).float()

  def terminated(self) -> torch.Tensor:
    """``cage_drop`` for the *upcoming* termination check."""
    return self.counter >= int(self._spec.max_outside_steps)


class CommandModel:
  """The goal state machine, with goal *sampling* left to the caller.

  The recursion is separable from the draw: everything in
  ``InHandPoseReachCommand._update_command`` after the errors is a function of
  the current goal and the state, and the draw is what happens to the envs the
  recursion flags. Keeping them apart is what lets the recursion be checked
  against the oracle with the recorded goals as exogenous input -- a parity
  test that also had to reproduce the sampler would fail for reasons that have
  nothing to do with the state machine.

  ``goal_pos_w``/``goal_quat_w`` are expected **already re-expressed in the
  world frame for this step** (``_express_goal_in_world``), because that is what
  everything downstream reads. In imagination the caller re-expresses from the
  predicted palm pose.
  """

  def __init__(self, spec: CommandSpec, num_envs: int, device=None):
    self._spec = spec
    self.num_envs = num_envs
    self._device = device or "cpu"
    self.hold_counter = torch.zeros(num_envs, device=self._device)
    self.goal_timer = torch.zeros(num_envs, device=self._device)
    self.goal_reach_count = torch.zeros(num_envs, device=self._device)
    self.in_success_window = torch.zeros(
      num_envs, dtype=torch.bool, device=self._device
    )
    self.window_timer = torch.zeros(num_envs, device=self._device)
    self.reward_hold_counter = torch.zeros(num_envs, device=self._device)
    #: Flags published for the reward, i.e. the values the *next* step's
    #: ``reward_manager.compute`` reads. ``within_threshold`` and
    #: ``success_achieved`` are cleared on a switch step deliberately.
    self.within_threshold = torch.zeros(
      num_envs, dtype=torch.bool, device=self._device
    )
    self.success_achieved = torch.zeros(
      num_envs, dtype=torch.bool, device=self._device
    )
    self.goal_switched = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
    self.reward_window_timer = torch.zeros(num_envs, device=self._device)
    self.reward_hold_counter_snapshot = torch.zeros(num_envs, device=self._device)

  def reset(self, env_ids: torch.Tensor) -> None:
    for tensor in (
      self.hold_counter,
      self.goal_timer,
      self.goal_reach_count,
      self.window_timer,
      self.reward_hold_counter,
      self.reward_window_timer,
      self.reward_hold_counter_snapshot,
    ):
      tensor[env_ids] = 0.0
    for flag in (
      self.in_success_window,
      self.within_threshold,
      self.success_achieved,
      self.goal_switched,
    ):
      flag[env_ids] = False

  def _min_goal_steps(self, step_dt: float) -> int:
    return max(int(self._spec.min_goal_interval / step_dt), 0)

  def _max_goal_steps(self, step_dt: float) -> int:
    return max(int(self._spec.goal_switch_timeout / step_dt), 0)

  def step(
    self,
    obj_pos_w: torch.Tensor,
    obj_quat_w: torch.Tensor,
    goal_pos_w: torch.Tensor,
    goal_quat_w: torch.Tensor,
    step_dt: float,
    env_ids: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Advance the machine; return which envs must draw a new goal.

    The caller draws for exactly the returned ids and writes the new goal
    before the next call. ``env_ids`` restricts the update to a subset, which is
    what a reset is: the env resamples one env and leaves the rest of the batch
    alone, and the tensors passed in are then the subset's rows.
    """
    ids: slice | torch.Tensor = slice(None) if env_ids is None else env_ids
    goal_timer = self.goal_timer[ids] + 1
    ori_err = quat_error_magnitude(obj_quat_w, goal_quat_w)
    pos_err = torch.linalg.vector_norm(obj_pos_w - goal_pos_w, dim=-1)
    within = (ori_err < self._spec.ori_threshold) & (
      pos_err < self._spec.pos_threshold
    )

    approaching = ~self.in_success_window[ids]
    hold_counter = torch.where(
      approaching & within,
      self.hold_counter[ids] + 1,
      torch.where(approaching, torch.zeros_like(goal_timer), self.hold_counter[ids]),
    )
    just_succeeded = approaching & (
      hold_counter >= self._spec.success_hold_steps
    )

    in_success_window = self.in_success_window[ids] | just_succeeded
    window_timer = torch.where(
      just_succeeded, torch.zeros_like(self.window_timer[ids]), self.window_timer[ids]
    )
    hold_counter = torch.where(
      just_succeeded, torch.zeros_like(hold_counter), hold_counter
    )
    self.goal_reach_count[ids] = (
      self.goal_reach_count[ids] + just_succeeded.float()
    )

    window_mask = in_success_window
    window_timer = torch.where(window_mask, window_timer + 1, window_timer)

    reward_hold_counter = torch.where(
      window_mask & within,
      self.reward_hold_counter[ids] + 1,
      self.reward_hold_counter[ids],
    )
    reward_hold_counter = torch.where(
      just_succeeded, torch.zeros_like(reward_hold_counter), reward_hold_counter
    )

    should_switch = (
      window_mask
      & (window_timer >= self._spec.goal_switch_delay)
      & (goal_timer >= self._min_goal_steps(step_dt))
    )
    max_goal_steps = self._max_goal_steps(step_dt)
    if max_goal_steps > 0:
      should_switch = should_switch | (goal_timer >= max_goal_steps)

    self.goal_switched[ids] = should_switch
    self.reward_window_timer[ids] = window_timer.clone()
    self.reward_hold_counter_snapshot[ids] = reward_hold_counter.clone()

    zero = torch.zeros_like(hold_counter)
    in_success_window = torch.where(
      should_switch, torch.zeros_like(in_success_window), in_success_window
    )
    window_timer = torch.where(should_switch, zero, window_timer)
    hold_counter = torch.where(should_switch, zero, hold_counter)
    goal_timer = torch.where(should_switch, zero, goal_timer)
    reward_hold_counter = torch.where(should_switch, zero, reward_hold_counter)

    self.within_threshold[ids] = within & ~should_switch
    self.success_achieved[ids] = just_succeeded & ~should_switch

    self.hold_counter[ids] = hold_counter
    self.goal_timer[ids] = goal_timer
    self.in_success_window[ids] = in_success_window
    self.window_timer[ids] = window_timer
    self.reward_hold_counter[ids] = reward_hold_counter
    switched = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self._device
    )
    switched[ids] = should_switch
    return switched

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Reward terms for continuous in-hand spin about one of the object's own axes.

Which axis is a task parameter (``object_local_axis``, default +Z); see
``mdp/spin_axis.py`` for the frame conventions.

Only the spin-specific terms live here. The generic penalties (hand pose, action
rate, torque, tip slide, cage escape, finger self-collision, palm detach) are
reused verbatim from ``reorient.mdp``.

Design notes worth knowing before tuning:

**Finite differences, not ``root_link_ang_vel_w``.** ``cvel`` reports the
instantaneous angular velocity at the *last physics substep*, and rewards are
always evaluated at the same substep phase (5 of 5). That is phase-locked
sampling: a 20 Hz limit cycle with the right phase can show a persistently
positive sampled omega while the net rotation is zero. With a 30 g object on soft
contacts that is a reachable exploit, not a hypothetical one. Differencing the
quaternion across the whole control step measures net *displacement* and is
immune. This is also what HORA does (``allegro_hand_hora.py`` ``compute_reward``).

**Normalized by the curriculum target.** HORA clips at a fixed +/-0.5 rad/s. Our
target sweeps 0.5 -> 2.0 rad/s, so an unnormalized reward would change magnitude
4x mid-training and wreck the value function's scale. Emitting
``spin / omega_target`` keeps the weight a true constant and gives the term a
readable meaning: "fraction of the target rate achieved".
"""

from __future__ import annotations

import math

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

from stella_reorientation.tasks.reorient.mdp.rewards import tolerance_linear
from stella_reorientation.tasks.tip_spin.mdp.spin_axis import (
  object_axis_in_hand_root,
  resolve_local_axis,
  spin_axis_w,
  target_axis_in_object_frame,
)
from stella_reorientation.tasks.tip_spin.mdp.spin_state import (
  get_tip_spin_state,
  reset_tip_spin_state,
)
from stella_reorientation.utils.curriculum import get_curriculum_value

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_DEFAULT_PALM_CFG = SceneEntityCfg("robot", body_names=(".*_palm_link",))


def _resolve_palm_body_id(robot, cfg: SceneEntityCfg) -> int:
  """Resolve the palm body index, tolerating an unresolved default cfg.

  The manager resolves ``SceneEntityCfg`` objects passed through term ``params``,
  but default keyword values keep ``body_ids == slice(None)``.
  """
  body_ids = cfg.body_ids
  if isinstance(body_ids, slice):
    resolved, _ = robot.find_bodies(cfg.body_names)
    return int(resolved[0])
  return int(body_ids[0])


class SpinRateReward(ManagerTermBase):
  """Reward net rotation about the palm-fixed target axis, per control step.

  Returns ``clamp(spin / omega_target, -1, +1)`` where ``spin`` is the
  finite-difference angular rate projected on the target axis. Also refreshes the
  shared :class:`TipSpinState` that the ``spin_progress`` observation, the speed
  curriculum, and the spin metrics all read — which is why this term must never be
  given ``weight=0.0`` (``RewardManager.compute`` skips zero-weight terms
  entirely, freezing the cache and starving every consumer).
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    if cfg.weight == 0.0:
      raise ValueError(
        "SpinRateReward weight must not be 0: this term also updates the shared "
        "TipSpinState consumed by the spin_progress obs, the spin_speed "
        "curriculum, and the spin metrics. RewardManager skips zero-weight terms."
      )
    params = cfg.params
    self._object_cfg: SceneEntityCfg = params.get("object_cfg", _DEFAULT_OBJECT_CFG)
    self._robot_cfg: SceneEntityCfg = params.get("robot_cfg", _DEFAULT_PALM_CFG)
    self._curriculum_term: str = params.get("curriculum_term", "spin_speed")
    self._default_target_speed: float = params.get("default_target_speed", 0.5)
    self._direction: float = params.get("direction", 1.0)
    # Reject physically implausible FD spikes before they reach the reward. A
    # 30 g object on soft fingertip contacts shows occasional 10-25 rad/s
    # single-step transients from the contact solver; without this the normalized
    # reward saturates at +/-1 on solver noise instead of on real rotation.
    self._max_plausible_rate: float = params.get("max_plausible_rate", 8.0)
    # Credit rotation only while the object is actually held. MEASURED: without this
    # the 1500-iteration policy earned +0.227/step of spin reward WHILE airborne
    # (zero fingertip contact), which made a throw-and-catch gait profitable --
    # 20+ step flights, only 56 % caught, and every death occurred with exactly
    # 0.00 fingertips touching. Free-flight rotation is not in-hand manipulation and
    # must not be paid for. The gate is applied to the REWARD only; the shared
    # TipSpinState still records the true rate so metrics and the curriculum measure
    # physics rather than a shaped signal.
    self._require_contact: bool = params.get("require_contact", True)
    self._tip_sensor_name: str = params.get("tip_sensor_name", "tip_object_contact")
    # "step" pays the instantaneous projection (the original). "window" pays NET
    # rotation over the last SPIN_WINDOW_STEPS, so shaking cancels instead of
    # scoring. Opt-in: the shipped +Z and +Y policies were trained on "step" and
    # changing the default would silently invalidate them.
    self._rate_mode: str = params.get("rate_mode", "step")
    if self._rate_mode not in ("step", "window", "cumulative"):
      raise ValueError(
        f"rate_mode must be 'step', 'window', or 'cumulative', got {self._rate_mode!r}"
      )
    # Alignment gate (the ball "spins fast but cocked" fix, re-introduced in
    # simplified form 2026-08-27). Multiplies the spin reward by
    # ``cos(object +Z, palm +X)`` -- the SAME tilt the additive
    # ``object_z_palm_x`` term measures. That additive ±5/-6 binary term could not
    # correct the tilt: it saturates at a fixed -6/step whether the ball is 36° or
    # 90° off, so a policy whose fastest spin comes at ~61° feels no gradient back
    # toward alignment (X10 MEASURED: net spin 0.41 rad/s, tilt 61°). A cosine
    # kernel has gradient everywhere (=-sin(tilt), steepest right where the ball
    # sits), so un-cocking immediately recovers spin credit and the only reward
    # path becomes "aligned AND turning". ``0.0`` (default) disables it, leaving
    # nailong and every non-ball task bit-identical.
    self._align_gate_weight: float = float(params.get("align_gate_weight", 0.0))
    if not 0.0 <= self._align_gate_weight <= 1.0:
      raise ValueError(
        f"align_gate_weight must be in [0, 1], got {self._align_gate_weight}"
      )
    # Lift gate (the ball "spins while riding the cup" fix, 2026-09-14). Multiplies
    # the spin reward by the object's palm-frame +X lift, ``clamp(x / clear_z, 0,
    # 1)`` -- the exact complementary measure of ``palm_distance_penalty`` (which
    # pays ``weight * (1 - lift)``). Together they make "spin while sunk in the cup"
    # worthless: the spin reward is scaled toward 0 exactly as the centre sinks
    # toward the palm, so the only reward path is "lifted AND turning". This is the
    # structural counterpart of ``object_z_palm_x``'s require_spin -- alignment
    # requires spin, and now spin requires lift; without it the policy earns full
    # spin credit in the cup and the additive drop/lift penalties cannot compete.
    # ``0.0`` (default) disables it, leaving nailong and every non-ball task
    # bit-identical.
    self._lift_gate_weight: float = float(params.get("lift_gate_weight", 0.0))
    if not 0.0 <= self._lift_gate_weight <= 1.0:
      raise ValueError(
        f"lift_gate_weight must be in [0, 1], got {self._lift_gate_weight}"
      )
    self._lift_gate_clear_z: float = float(params.get("lift_gate_clear_z", 0.085))
    if self._lift_gate_clear_z <= 0.0:
      raise ValueError(
        f"lift_gate_clear_z must be > 0, got {self._lift_gate_clear_z}"
      )
    # Penalty slope beyond ``overspeed_reference``. 0.0 = the historical
    # behaviour, where the reward saturates at +1 and every rate above target is
    # worth exactly the same -- so the target is a floor the policy is free to
    # blow past, not a speed it is asked to hold. MEASURED: released policies
    # reach 2.3-2.8 rad/s against a 2.0 endpoint, i.e. the ceiling stops binding
    # entirely. Only the _slow tasks set it; changing the default would silently
    # invalidate the shipped +Y/+Z checkpoints.
    self._overspeed_slope: float = float(params.get("overspeed_slope", 0.0))
    if self._overspeed_slope < 0.0:
      raise ValueError(
        f"overspeed_slope must be >= 0, got {self._overspeed_slope}"
      )
    # The speed the penalty is measured against, rad/s, FIXED for the whole run.
    #
    # Deliberately NOT the curriculum target. That target is a *lower* expectation
    # that ramps from 0.3 by 0.1 per promotion (~50 iterations), so measuring the
    # cap against it makes the cap ratchet along with it and punish exactly the
    # exploration the curriculum exists to elicit.
    #
    # MEASURED, and the reason this is a separate parameter: with the penalty
    # normalized by the curriculum target, 19 iterations into a +Y_slow run the
    # policy was turning 0.88 rad/s while the target still sat at its 0.3 floor.
    # The ratio saturated the penalty and ``spin_rate`` settled at -3.2 -- by a
    # wide margin the largest term in the set, and negative. The task reward was
    # actively punishing rotation.
    #
    # So the two roles stay separate: pay for progress toward the moving target,
    # charge for exceeding the fixed cap.
    reference = params.get("overspeed_reference")
    self._overspeed_reference: float = (
      float(reference) if reference is not None else float("inf")
    )
    if self._overspeed_slope > 0.0 and not math.isfinite(
      self._overspeed_reference
    ):
      raise ValueError(
        "overspeed_slope > 0 requires a finite overspeed_reference (the rad/s "
        f"the cap is measured against); got {reference!r}. Defaulting to an "
        "infinite cap would disable the limit while the run still looked "
        "configured for it."
      )
    if self._overspeed_reference <= 0.0:
      raise ValueError(
        f"overspeed_reference must be > 0, got {self._overspeed_reference}"
      )
    # Which of the object's OWN axes to spin about. Defaults to +Z, the task's
    # historical setting, so an unparameterized config is bit-identical.
    #
    # ``direction`` is folded in HERE rather than passed separately, which is
    # algebraically identical for the target axis (normalising ``d * R^-1 R_o a``
    # equals scaling the result by ``d``) but additionally keeps the tilt
    # reference consistent with it. Passing the two apart is a latent bug: with
    # direction=-1 the target axis flips while an unsigned +Z tilt reference does
    # not, so ``cos_tilt`` reads -1 at PERFECT alignment and axis_align pays 0.
    base_axis = resolve_local_axis(params.get("object_local_axis"))
    self._local_axis: tuple[float, float, float] = tuple(
      float(self._direction) * c for c in base_axis
    )

    robot = env.scene[self._robot_cfg.name]
    obj = env.scene[self._object_cfg.name]
    self._palm_body_id = _resolve_palm_body_id(robot, self._robot_cfg)

    # Which frame the commanded spin axis lives in (see make_tip_spin_env_cfg):
    #   "object" -> the object's own body axis mapped into the hand root frame
    #               (the historical behaviour, bit-identical to before),
    #   "palm"   -> the palm frame's own axis directly -- the ball only ever
    #               commands palm +Z, because for a sphere no body axis means
    #               anything and its default pose is arbitrary.
    axis_frame = params.get("axis_frame", "object")
    if axis_frame not in ("object", "palm"):
      raise ValueError(
        f"axis_frame must be 'object' or 'palm', got {axis_frame!r}"
      )
    hand_default_q = robot.data.default_root_state[0:1, 3:7]
    obj_default_q = obj.data.default_root_state[0:1, 3:7]

    local_axis_t = torch.tensor(
      self._local_axis, device=env.device, dtype=torch.float32
    ).unsqueeze(0)
    if axis_frame == "object":
      # Palm-frame spin axis, derived from the configured default poses.
      # For the shipped v4 nailong grasp about +Z this is
      # (+0.95589, +0.17415, +0.23651). direction is already folded into
      # ``self._local_axis``, hence direction=1.0 here.
      self._axis_in_root = object_axis_in_hand_root(
        hand_default_q,
        obj_default_q,
        local_axis=local_axis_t.to(robot.data.default_root_state.dtype),
        direction=1.0,
      )[0]
    else:
      # right_palm_link is the hand ROOT body at identity pose, so the palm
      # frame IS the hand-root frame and palm +Z = (0, 0, 1) with the sign of
      # ``self._local_axis`` (direction already folded in) -- reusing it keeps
      # cos_tilt at +1 for perfect alignment, exactly as in the object branch.
      self._axis_in_root = local_axis_t.to(robot.data.default_root_state.dtype)[0]

    # The object-body vector aligned with the commanded axis at the carrying
    # pose. The tilt measurement (``__call__`` below) and the reset event's
    # free-spin/tilt must reference THIS marker, not the bare body axis, or the
    # nominal reset pose is penalised whenever the two differ -- in "object"
    # mode the body axis maps into the palm frame, so if the target STAYED the
    # body axis while only the tilt marker moved to palm +Z, cos_tilt at reset
    # would read cos(67.8deg) ~= 0.38 and axis_align (weight 6) would charge the
    # exact pose the task starts from. In "object" mode this reduces to the body
    # axis; in "palm" mode it is the body vector always aligned with palm +Z.
    self._marker_in_object = target_axis_in_object_frame(
      hand_default_q, obj_default_q, self._axis_in_root.unsqueeze(0)
    )[0]

  @property
  def axis_in_root(self) -> torch.Tensor:
    """The commanded spin axis in the hand-root (== palm) frame."""
    return self._axis_in_root

  @property
  def local_axis(self) -> tuple[float, float, float]:
    """The object-body-frame axis being spun, sign included."""
    return self._local_axis

  @property
  def marker_in_object(self) -> torch.Tensor:
    """Object-body unit axis aligned with the commanded axis at the carrying pose.

    Equal to :attr:`local_axis` under ``axis_frame="object"``; under
    ``axis_frame="palm"`` it is the fixed body vector that stays parallel to the
    palm z axis whenever the object is carried (and therefore while it spins
    about the palm axis). This is the reference the tilt measurement and
    ``measure_spin_axis.py`` decode the observed rotation against.
    """
    return self._marker_in_object

  def rate_reward(self, rate: torch.Tensor, target: float) -> torch.Tensor:
    """Reward for a signed spin rate, optionally charging for overspeed.

    Two independent parts:

    - progress toward the CURRICULUM target, ``clamp(rate / target, -1, 1)``;
    - a penalty for exceeding the FIXED ``overspeed_reference``, which is what
      makes the configured speed an actual setpoint rather than a floor.

    With ``overspeed_slope == 0`` the second part vanishes and this is exactly
    the original ``clamp(rate / target, -1, 1)``.

    The penalty reads ``|rate|``: turning fast the wrong way is no less of a
    hardware problem than turning fast the right way.

    Exposed as a method (not a closure) so the unit tests can exercise the curve
    without constructing an environment.
    """
    reward = (rate / target).clamp(-1.0, 1.0)
    if self._overspeed_slope <= 0.0:
      return reward
    excess = (rate.abs() / self._overspeed_reference - 1.0).clamp_min(0.0)
    return (reward - self._overspeed_slope * excess).clamp_min(-1.0)

  def reset(self, env_ids) -> None:
    reset_tip_spin_state(get_tip_spin_state(self._env), env_ids)

  def __call__(
    self,
    env,
    object_cfg: SceneEntityCfg | None = None,
    robot_cfg: SceneEntityCfg | None = None,
    curriculum_term: str | None = None,
    default_target_speed: float | None = None,
    direction: float | None = None,
    object_local_axis: str | tuple[float, float, float] | None = None,
    rate_mode: str | None = None,
    max_plausible_rate: float | None = None,
    require_contact: bool | None = None,
    tip_sensor_name: str | None = None,
    overspeed_slope: float | None = None,
    overspeed_reference: float | None = None,
    axis_frame: str | None = None,
    align_gate_weight: float | None = None,
    lift_gate_weight: float | None = None,
    lift_gate_clear_z: float | None = None,
  ) -> torch.Tensor:
    del direction, object_local_axis, rate_mode  # baked in at init
    del overspeed_slope, overspeed_reference, axis_frame  # baked in at init
    del align_gate_weight, lift_gate_weight, lift_gate_clear_z  # baked in at init
    object_cfg = self._object_cfg if object_cfg is None else object_cfg
    curriculum_term = (
      self._curriculum_term if curriculum_term is None else curriculum_term
    )
    default_target_speed = (
      self._default_target_speed
      if default_target_speed is None
      else default_target_speed
    )
    max_rate = (
      self._max_plausible_rate if max_plausible_rate is None else max_plausible_rate
    )
    require_contact = (
      self._require_contact if require_contact is None else require_contact
    )
    tip_sensor_name = (
      self._tip_sensor_name if tip_sensor_name is None else tip_sensor_name
    )

    robot = env.scene[self._robot_cfg.name]
    obj = env.scene[object_cfg.name]
    state = get_tip_spin_state(env)

    quat = obj.data.root_link_quat_w
    palm_quat_w = robot.data.body_link_pose_w[:, self._palm_body_id, 3:7]
    axis_w = spin_axis_w(palm_quat_w, self._axis_in_root.to(quat.dtype))

    # Net rotation over one control step, projected on the target axis.
    q_rel = quat_mul(quat, quat_inv(state.prev_object_quat))
    omega = axis_angle_from_quat(q_rel) / env.step_dt
    omega = omega.clamp(-float(max_rate), float(max_rate))
    spin = (omega * axis_w).sum(dim=-1)
    # First step after a reset differences across the reset teleport -> discard.
    spin = torch.where(state.valid, spin, torch.zeros_like(spin))
    omega = torch.where(state.valid.unsqueeze(-1), omega, torch.zeros_like(omega))

    # Tilt is measured on the axis being SPUN, not unconditionally on the object's
    # +Z. Rotation about an axis leaves that axis invariant, which is what makes
    # this term orthogonal to spin_rate (see spin_axis_alignment). Measuring +Z
    # while spinning about +X would instead penalise the commanded motion itself.
    # The reference is the MARKER (see __init__): at the carrying pose it aligns
    # with the commanded axis, so the nominal pose reads cos_tilt = 1.
    spun_local = torch.zeros_like(axis_w)
    spun_local[:] = self._marker_in_object.to(axis_w.dtype)
    obj_axis_w = quat_apply(quat, spun_local)
    cos_tilt = (obj_axis_w * axis_w).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)

    # --- refresh shared state ---
    state.prev_object_quat = quat.clone()
    state.valid = torch.ones_like(state.valid)
    state.spin_rate = spin
    state.omega_fd = omega
    state.cos_tilt = cos_tilt
    state.episode_spin_sum += spin
    state.episode_spin_count += 1.0
    state.total_revolutions += spin * env.step_dt / (2.0 * torch.pi)

    target = max(
      float(get_curriculum_value(env, curriculum_term, default_target_speed)), 1e-3
    )

    if self._rate_mode == "window":
      # Ring-buffer the per-step INCREMENT (rad), then pay the net sum over the
      # window converted back to a rate. Back-and-forth motion cancels in the
      # sum, so only displacement is rewarded.
      w = state.spin_window.shape[1]
      idx = state.spin_window_pos
      state.spin_window[torch.arange(env.num_envs, device=spin.device), idx] = (
        spin * env.step_dt
      )
      state.spin_window_pos = (idx + 1) % w
      state.spin_window_fill = (state.spin_window_fill + 1.0).clamp(max=float(w))
      # Divide by the elapsed time the window actually covers, not the full
      # window, so a partly-filled buffer after a reset is not read as a stall.
      elapsed = (state.spin_window_fill * env.step_dt).clamp_min(env.step_dt)
      net_rate = state.spin_window.sum(dim=-1) / elapsed
      reward = self.rate_reward(net_rate, target)
    elif self._rate_mode == "cumulative":
      # Cumulative net rotation: pay the running episode mean of the signed spin
      # (rad/s), clamped LINEARLY -- NOT the signed-symmetric ±1 rate_reward.
      # That clamp is exactly the ratchet bug: both the slow ~+0.59 rad/s creep
      # and the fast ~-1.34 rad/s snap saturate to ±1, so the reward scores time
      # asymmetry (74% forward vs 26% backward) instead of net rotation. Here a
      # backward step claws back forward credit, so a +90°/−90° ratchet nets ~0
      # and is no longer worth doing. Upper clip 3× target (>1 also damping
      # overspeed); any downward net is at most −1× target.
      net_rate = state.episode_spin_sum / state.episode_spin_count.clamp_min(1.0)
      reward = (net_rate / target).clamp(-1.0, 3.0)
    else:
      reward = self.rate_reward(spin, target)

    if self._align_gate_weight > 0.0:
      # Structural "aligned AND turning" gate: pay the spin reward only as far as
      # the object's +Z is held along palm +X. Dead-zone cosine² kernel: full spin
      # credit inside the 35° "aligned" threshold (the same tolerance
      # object_z_palm_x_alignment's upright_bound≈0.61 rad uses), then a cosine²
      # falloff past it. Normalizing to cos(35°) plants the cliff at 35° rather than
      # 0°, so a 36° hold is dragged back under the line instead of being taxed
      # toward a perfect 0°. Anti-parallel (+Z at palm -X) still closes the gate.
      obj_z = torch.zeros_like(quat[..., :3])
      obj_z[..., 2] = 1.0
      obj_z_w = quat_apply(quat, obj_z)
      palm_x = torch.zeros_like(palm_quat_w[..., :3])
      palm_x[..., 0] = 1.0
      palm_x_w = quat_apply(palm_quat_w, palm_x)
      cos = (obj_z_w * palm_x_w).sum(dim=-1).clamp(0.0, 1.0)
      cos35 = math.cos(math.radians(35.0))
      align = ((cos / cos35).clamp(max=1.0)) ** 2
      reward = reward * (self._align_gate_weight * align + (1.0 - self._align_gate_weight))

    if self._lift_gate_weight > 0.0:
      # Lift gate: pay the spin reward only as far as the object centre is off the
      # palm along the palm normal (+X). Reads the SAME measure as
      # ``object_distance_to_palm`` and ``palm_distance_penalty``, so a cup-riding
      # object earns a spin-credit fraction exactly equal to ``1 - (its
      # palm_distance penalty fraction)`` -- the two terms are complementary on one
      # physical quantity. ``clamp(x / clear_z, 0, 1)`` is full credit at the orbit
      # and 0 at the palm plane, so "spin while riding the cup" stops paying.
      palm_pos_w = robot.data.body_link_pose_w[:, self._palm_body_id, :3]
      obj_pos_w = obj.data.root_link_pos_w
      x_in_palm = quat_apply_inverse(palm_quat_w, obj_pos_w - palm_pos_w)[:, 0]
      lift = (x_in_palm / self._lift_gate_clear_z).clamp(0.0, 1.0)
      reward = reward * (
        self._lift_gate_weight * lift + (1.0 - self._lift_gate_weight)
      )

    if require_contact:
      # Zero the reward (not the recorded state) whenever nothing holds the object.
      tip = env.scene[tip_sensor_name]
      if tip.data.found is not None:
        held = tip.data.found.sum(dim=-1) > 0
        reward = torch.where(held, reward, torch.zeros_like(reward))
    return reward


def _spin_gate(
  env,
  curriculum_term: str,
  default_target_speed: float,
  floor: float = 0.3,
) -> torch.Tensor:
  """Scale factor in ``[floor, 1]`` tracking how much of the target rate is delivered.

  The ``floor`` is what makes this usable as a gate rather than a trap. A pure
  multiplicative gate (floor 0) creates an absorbing state: once the spin rate
  decays, every gated term drops to zero simultaneously and stops providing any
  gradient back toward rotating, leaving ``spin_rate`` alone against the drop risk.
  MEASURED with floor 0: the policy slid from 0.407 to 0.077 rad/s over 308
  iterations -- the same collapse as with no gate at all, merely slower. A 0.3 floor
  keeps the "hold the object properly" signal alive at low speed while still paying
  most of the reward only for rotation.
  """
  target = max(
    float(get_curriculum_value(env, curriculum_term, default_target_speed)), 1e-3
  )
  progress = (get_tip_spin_state(env).spin_rate.abs() / target).clamp(0.0, 1.0)
  return float(floor) + (1.0 - float(floor)) * progress


def spin_axis_alignment(
  env,
  upright_bound: float = 0.35,
  margin: float = 2.79,
  require_spin: bool = True,
  curriculum_term: str = "spin_speed",
  default_target_speed: float = 0.5,
) -> torch.Tensor:
  """Keep the object's spin axis near the target axis (anti-tumble).

  Reads ``cos_tilt`` from the shared state, so it costs nothing beyond an acos.

  This does NOT fight ``spin_rate``: the commanded rotation is *about* the
  object's own spin axis, which leaves that axis invariant, so the two terms act
  on orthogonal parts of the tangent space — full speed and perfect alignment
  score 1.0 on both simultaneously. That argument holds for ANY choice of
  ``object_local_axis``, which is why ``SpinRateReward`` measures the tilt of the
  axis it was told to spin rather than of the object's +Z.

  It is also not strictly required (``spin = omega . axis`` already decays as
  ``cos(tilt)``), but ``cos`` is second-order flat near 0deg and therefore gives no
  gradient for *recovering* from a tilt. A dead-zone linear kernel supplies that:
  free inside ``upright_bound``, decaying to 0 at ``upright_bound + margin``.

  Args:
    upright_bound: tilt (rad) that is penalty-free. 0.35 rad ~= 20deg.
    margin: additional tilt (rad) over which the reward decays to 0. 2.79 rad puts
      the zero at ~180deg, i.e. the kernel stays non-flat over the ENTIRE reachable
      range. MEASURED: with the original 0.90 (zero at ~72deg) the mean tilt settled
      at ~68deg, where the term is already ~0.03 and flat -- so precisely in the
      regime the policy occupied there was no recovery gradient at all, and the
      anti-tumble term did nothing.
    require_spin: scale by ``min(1, |spin| / target)`` so staying upright pays only
      while the object is actually turning.

      MEASURED, and this is the term that broke the v2 run: a do-nothing policy
      collected +0.263/step here, the single largest reward in the whole set and
      more than the 0.10 it earned from every other source combined. Under the v1
      fingertip pinch staying upright was hard, so this was earned; the v2
      four-finger enclosure holds the object upright by construction, which turned
      it into free money and drove spin rate from 0.234 to 0.043 rad/s over 187
      iterations. Anti-tumble is a qualifier on good rotation, not an end in itself.
  """
  state = get_tip_spin_state(env)
  tilt = torch.acos(state.cos_tilt)
  aligned = tolerance_linear(tilt, bounds=(0.0, upright_bound), margin=margin)
  if not require_spin:
    return aligned
  return aligned * _spin_gate(env, curriculum_term, default_target_speed)


def spin_axis_wobble_penalty(env, clip: float = 5.0) -> torch.Tensor:
  """Penalize finite-difference angular rate perpendicular to the target axis.

  Complements :func:`spin_axis_alignment`, which only sees accumulated tilt.

  Uses the SAME finite-difference omega as the main reward, not
  ``root_link_ang_vel_w``. Measured on this scene, the raw ``cvel`` magnitude on
  the 30 g nailong reaches 160 rad/s of pure contact-solver jitter — feeding that
  into a penalty produced a term ~4 orders of magnitude larger than the task
  reward and swamped everything. The FD value over a full control step is the
  physically meaningful rate.

  Args:
    clip: cap on the perpendicular rate, rad/s. Bounds the term's contribution so
      a single bad contact frame cannot dominate an episode.
  """
  state = get_tip_spin_state(env)
  perp = state.omega_fd - state.spin_rate.unsqueeze(-1) * _axis_unit(env)
  return perp.norm(dim=-1).clamp(max=float(clip))


def _axis_unit(env) -> torch.Tensor:
  """Current world-frame spin axis, recovered from the reward term's config.

  Read back from the instantiated ``SpinRateReward`` so the axis definition lives
  in exactly one place.
  """
  term = env.reward_manager.get_term_cfg("spin_rate").func
  robot = env.scene["robot"]
  palm_ids, _ = robot.find_bodies((".*_palm_link",))
  palm_quat_w = robot.data.body_link_pose_w[:, int(palm_ids[0]), 3:7]
  return spin_axis_w(palm_quat_w, term.axis_in_root.to(palm_quat_w.dtype))


def joint_work_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  clip: float = 4.0,
) -> torch.Tensor:
  """Squared net mechanical power, ``(sum_j tau_j * qdot_j)^2`` (HORA ``workPenaltyScale``).

  Distinct from ``torque_penalty`` in a way that matters here. The torque term is
  ``sum(tau^2)``: it prices *effort*, and it charges the same amount for pressing
  hard against a stationary object as for a fast swing. This term is the product
  of torque and velocity, so it only charges when the hand is actually doing work
  on the world -- holding a firm grip is free, whipping a finger through the air is
  not.

  That asymmetry is the reason to try it. Four experiments that varied the torque
  weight all failed, in both directions: -4.0 cost 9.1 % and the original -24.0 was
  rejected earlier for freezing the policy. A term that cannot distinguish gripping
  from swinging has no setting that both permits a firm grasp and forbids violent
  gaiting, which is exactly the trade the task needs. Work separates them.

  HORA weights this at -2.0, its single largest penalty, against a rotate reward of
  1.0 -- a much heavier hand than our torque term applies.

  Args:
    clip: cap on the squared power before weighting. A dropped object being
      slapped by a finger produces a transient far above anything seen in normal
      gaiting; without a cap that single frame would dominate the episode return,
      the same failure mode ``object_linvel_penalty`` clips against.
  """
  robot = env.scene[asset_cfg.name]
  torques = robot.data.actuator_force[:, asset_cfg.actuator_ids]
  # joint_vel is indexed by JOINT, actuator_force by ACTUATOR. On Gaia20 these
  # differ (20 joints, 16 actuators), so the driven joints must be selected
  # explicitly rather than assuming the two line up.
  vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  power = (torques * vel).sum(dim=-1)
  return power.square().clamp(max=float(clip))


def object_linvel_penalty(
  env,
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  clip: float = 0.5,
) -> torch.Tensor:
  """L1 norm of the object's linear velocity (HORA ``objLinvelPenaltyScale``).

  Spinning in place is the goal; translating is not. Keeps the object seated in
  the fingertip cage instead of sliding out of it.

  Args:
    clip: cap on the L1 norm, m/s. Essential rather than cosmetic: once the object
      is falling this term would otherwise grow without bound (a free fall reaches
      3 m/s here), producing a penalty that dwarfs every other term and drowns the
      learning signal in the very episodes the policy most needs to learn from.
      ``cage_escape`` already supplies the large, deliberate drop penalty.
  """
  obj = env.scene[object_cfg.name]
  return obj.data.root_link_lin_vel_w.abs().sum(dim=-1).clamp(max=float(clip))


def object_airborne_penalty(
  env,
  tip_sensor_cfg: SceneEntityCfg = SceneEntityCfg("tip_object_contact"),
  palm_sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_found"),
) -> torch.Tensor:
  """1.0 when nothing at all is touching the object.

  Closes the in-cage toss exploit: ``CageEscapePenalty`` only fires once the
  object leaves the hand's AABB, so an object tossed a couple of centimetres
  *inside* the fingertip cage is still "inside", spins with no friction losses,
  and would otherwise collect full spin reward. ``palm_detach_reward`` merely
  withholds a bonus there; this supplies an actual cost.

  Deliberately a separate additive term rather than a multiplicative gate on
  ``spin_rate``: a legitimate gait has momentary zero-contact frames, and gating
  would make the main reward chatter.

  .. note::
    ``ContactSensorCfg.num_slots`` is slots **per primary**, so ``found`` is
    ``(N, n_primaries * num_slots)`` -- 5 columns for the 5 fingertips, 11 for the
    palm+proximal bodies. Both are summed across all columns; indexing ``[:, 0]``
    would only inspect the first body.
  """
  tip: ContactSensor = env.scene[tip_sensor_cfg.name]
  palm: ContactSensor = env.scene[palm_sensor_cfg.name]
  if tip.data.found is None or palm.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  no_tip = tip.data.found.sum(dim=-1) == 0
  no_palm = palm.data.found.sum(dim=-1) == 0
  return (no_tip & no_palm).float()


def object_held_reward(
  env,
  tip_sensor_cfg: SceneEntityCfg = SceneEntityCfg("tip_object_contact"),
  palm_sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_found"),
  distal_sensor_cfg: SceneEntityCfg = SceneEntityCfg("distal_finger_object_found"),
  min_tips: int = 2,
  require_spin: bool = True,
  curriculum_term: str = "spin_speed",
  default_target_speed: float = 0.5,
) -> torch.Tensor:
  """Fingertip-held bonus: object clear of palm/proximal AND on >= ``min_tips`` tips.

  Same intent as reorient's ``palm_detach_reward``, but summed over *all* sensor
  columns and requiring a minimum number of fingertips. Reorient's version reads
  ``found[:, 0]``, which inspects only the first primary body -- fine there, but
  this task depends on the distinction, since holding the object on 2-3 fingertips
  is precisely the configuration a spin gait needs.
  """
  tip: ContactSensor = env.scene[tip_sensor_cfg.name]
  palm: ContactSensor = env.scene[palm_sensor_cfg.name]
  distal: ContactSensor = env.scene[distal_sensor_cfg.name]
  if tip.data.found is None or palm.data.found is None or distal.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  n_tips = (tip.data.found > 0).float().sum(dim=-1)
  no_palm = palm.data.found.sum(dim=-1) == 0
  on_distal = distal.data.found.sum(dim=-1) > 0
  held = (no_palm & on_distal & (n_tips >= float(min_tips))).float()
  if not require_spin:
    return held
  # Same rationale as axis_align/pad_contact: with a four-finger enclosure a good
  # hold is nearly free, so paying for it unconditionally makes standing still the
  # rational policy. Scale by delivered rotation.
  return held * _spin_gate(env, curriculum_term, default_target_speed)


def palm_distance_penalty(
  env,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  clear_z: float = 0.05,
) -> torch.Tensor:
  """Penalize the object center sitting in (or close to) the palm cup.

  Continuous counterpart to the binary ``no_palm`` conditions gating
  ``object_held_reward``/``PadContactReward``: those only withhold a bonus once
  the palm is touched, which gives no gradient in the whole "riding down onto
  the palm" regime. This term pays full strength when the object center is at
  the palm plane and is exactly 0 once it is ``clear_z`` [m] out along the palm
  normal (the fingertip orbit a spin gait should hold). The palm normal is the
  palm frame's +X axis (perpendicular to the palm plane), so this reads the
  palm-frame **x** component of the object centre -- the same measure as the
  ``object_distance_to_palm`` metric -- gravity-invariant under wrist DR. That
  component reads ~0.092 m at the calibrated grasp / fingertip orbit.

  Deliberately a raw geometry term, not contact-gated: the cup is usually
  touching the object LONG before the binary palm-contact flag flips, and the
  continuous signal is what steers the orbit up and clear.
  """
  robot = env.scene[robot_cfg.name]
  obj = env.scene[object_cfg.name]
  palm_id = _resolve_palm_body_id(robot, robot_cfg)
  palm_pos = robot.data.body_link_pose_w[:, palm_id, :3]
  palm_quat = robot.data.body_link_pose_w[:, palm_id, 3:7]
  obj_pos = obj.data.root_link_pos_w
  x_in_palm = quat_apply_inverse(palm_quat, obj_pos - palm_pos)[:, 0]
  return torch.clamp((clear_z - x_in_palm) / clear_z, min=0.0, max=1.0)


def fingertip_drop_penalty(
  env,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  floor_z: float = 0.085,
) -> torch.Tensor:
  """Penalize the object centre dropping below the fingertip support plane.

  Same palm-normal measure as :func:`palm_distance_penalty` (``x_in_palm``, the
  palm-frame **x** component of the object centre, i.e. the height along the
  palm normal +X, gravity-invariant under wrist DR), but a CLIFF instead of a
  soft lift: ``floor_z`` cuts the resting orbit with margin so the term is
  exactly 0 across the whole ride band and ramps linearly to 1 as the centre
  sinks from the floor toward the palm plane.
  That is the "the ball fell off the fingertips" cost: below ``floor_z`` the
  object is out of the fingertip support funnel, not merely riding low in the
  cup.

  Deliberately separate from ``palm_distance_penalty`` rather than a re-tuned
  ``clear_z``: the two have different semantics on the same measure. palm_distance
  is a gentle push acting from the natural orbit up -- a lift force; this term is
  a cliff at the fingertip line, prescribing that the drop itself is
  unacceptable. Off by default (weight 0.0); the ball task enables it with a
  negative weight.
  """
  robot = env.scene[robot_cfg.name]
  obj = env.scene[object_cfg.name]
  palm_id = _resolve_palm_body_id(robot, robot_cfg)
  palm_pos = robot.data.body_link_pose_w[:, palm_id, :3]
  palm_quat = robot.data.body_link_pose_w[:, palm_id, 3:7]
  obj_pos = obj.data.root_link_pos_w
  x_in_palm = quat_apply_inverse(palm_quat, obj_pos - palm_pos)[:, 0]
  return torch.clamp((floor_z - x_in_palm) / floor_z, min=0.0, max=1.0)


def object_z_palm_x_alignment(
  env,
  robot_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  upright_bound: float = 0.61,  # ~35 deg penalty-free (用户拍板：35° 内都算对齐)
  margin: float = 0.35,  # soft-transition band (rad); X7S2 value on the tolerance kernel
  require_spin: bool = True,
  curriculum_term: str = "spin_speed",
  default_target_speed: float = 0.5,
) -> torch.Tensor:
  """Keep the object's +Z body axis parallel to the palm's +X axis.

  The explicit orientation constraint for the ball's "spin about its own +Z with
  that +Z held along the palm's +X" strategy. Two parts to why it exists as its
  own term rather than folding into ``spin_axis_alignment``:

  * ``spin_axis_alignment`` (and ``SpinRateReward``'s internal ``cos_tilt``) both
    anchor to the axis direction the object STARTED at -- the default grasp's
    body vector mapped into the palm frame. That direction is whatever the npy
    happens to put the object's +Z at, not palm +X. This term anchors to palm +X
    explicitly, so the commanded holding orientation is decoupled from the reset
    pose and the policy is pulled toward it even when the grasp is off.
  * The spin axis is still the object's own +Z (``axis_frame="object"``,
    ``spin_axis="+Z"``), and rotation about +Z leaves +Z invariant, so this term
    is orthogonal to ``spin_rate`` exactly like ``spin_axis_alignment`` is --
    full speed and perfect alignment score 1.0 on both simultaneously.

  ``cos`` is signed (``acos`` of the raw dot), so anti-parallel (+Z pointing at
  palm -X) reads as full tilt and is penalised, matching ``spin_axis_alignment``'s
  directional convention. Gated on rotation by default for the same reason: a
  do-nothing policy holding the ball at the right tilt would otherwise collect
  the alignment reward for free and outbid any spin reward that carries drop
  risk. The gate is the soft curriculum ratio ``_spin_gate`` (X7S2 behaviour),
  and misalignment decays through a soft ``margin`` band rather than a hard cliff.
  """
  robot = env.scene[robot_cfg.name]
  obj = env.scene[object_cfg.name]
  palm_id = _resolve_palm_body_id(robot, robot_cfg)
  palm_quat = robot.data.body_link_pose_w[:, palm_id, 3:7]
  obj_quat = obj.data.root_link_quat_w

  obj_z = torch.zeros_like(obj_quat[..., :3])
  obj_z[..., 2] = 1.0
  obj_z_w = quat_apply(obj_quat, obj_z)

  palm_x = torch.zeros_like(palm_quat[..., :3])
  palm_x[..., 0] = 1.0
  palm_x_w = quat_apply(palm_quat, palm_x)

  cos = (obj_z_w * palm_x_w).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
  tilt = torch.acos(cos)
  aligned = tolerance_linear(tilt, bounds=(0.0, upright_bound), margin=margin)
  if not require_spin:
    return aligned
  return aligned * _spin_gate(env, curriculum_term, default_target_speed)


# ---------------------------------------------------------------------------
# Pad-contact continuity
# ---------------------------------------------------------------------------
# Fingertip pad ("指面") direction in each link_4 body frame. The thumb's link_4
# frame is rotated ~90 deg relative to the other fingers, so its pad faces body +X
# while every other finger's faces +Y. Measured by sweeping joint angles and
# checking contact alignment (0.92-0.99 stable); assuming +Y for all five made the
# thumb's pad contacts read as back contacts and forced opposition to 0.
# Source of truth: scripts/tools/calibrate_grasp.py ``_PAD_LOCAL_AXIS``.
_PAD_LOCAL_AXIS: dict[str, tuple[float, float, float]] = {
  "thumb": (1.0, 0.0, 0.0),
  "index": (0.0, 1.0, 0.0),
  "middle": (0.0, 1.0, 0.0),
  "ring": (0.0, 1.0, 0.0),
  "little": (0.0, 1.0, 0.0),
}
_FINGER_ORDER = ("thumb", "index", "middle", "ring", "little")


class PadContactReward(ManagerTermBase):
  """Reward keeping at least ``min_pads`` fingers in PAD contact with the object.

  A spin gait has to break and remake contacts, but it should never coast on zero
  or one contact point: with a single pad the object is free to pivot and topple,
  and with none it is in free flight (measured on the v1 policy: 20+ step flights,
  only 56 % of which were caught). Requiring two pads at all times is the weakest
  condition under which the object's orientation stays controllable throughout a
  regrasp.

  Pad contacts are distinguished from back-of-finger contacts by the angle between
  the contact normal and the fingertip's pad axis, so brushing the object with the
  back of a finger does not count as holding it.

  **Gated on rotation.** The reward is multiplied by ``min(1, |spin| / target)``, so
  holding still earns nothing. MEASURED without the gate: over 187 iterations the
  policy drove spin rate from 0.234 down to 0.043 rad/s (-82 %) while contacts rose
  to 3.59 and survival to 48.9 -- every stability metric improved and the task
  objective collapsed. With a four-finger enclosure, simply clamping down is a
  low-risk way to collect a standing +3.0/step, which outbids a spin reward that
  carries drop risk. Gating turns "keep two pads on the object" from a goal into a
  qualifier on *how* the rotation is produced, which is what it was meant to be.
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    params = cfg.params
    self._sensor_name: str = params.get(
      "sensor_cfg", SceneEntityCfg("tip_object_contact")
    ).name
    self._min_pads: int = params.get("min_pads", 2)
    self._cos_threshold: float = params.get("cos_threshold", 0.5)  # ~60 deg cone
    self._robot_name: str = params.get("robot_name", "robot")
    self._require_spin: bool = params.get("require_spin", True)
    self._curriculum_term: str = params.get("curriculum_term", "spin_speed")
    self._default_target_speed: float = params.get("default_target_speed", 0.5)

    robot = env.scene[self._robot_name]
    # Resolve tip bodies in the SAME order the contact sensor reports its slots,
    # otherwise the pad axis would be matched to the wrong finger.
    self._tip_body_ids = []
    self._pad_axes = []
    for finger in _FINGER_ORDER:
      ids, _ = robot.find_bodies((f".*_{finger}_link_4",))
      if not ids:
        continue
      self._tip_body_ids.append(int(ids[0]))
      self._pad_axes.append(_PAD_LOCAL_AXIS[finger])
    self._pad_axes_t = torch.tensor(self._pad_axes, device=env.device).unsqueeze(0)

  def __call__(
    self,
    env,
    sensor_cfg: SceneEntityCfg | None = None,
    min_pads: int | None = None,
    cos_threshold: float | None = None,
    robot_name: str | None = None,
    require_spin: bool | None = None,
    curriculum_term: str | None = None,
    default_target_speed: float | None = None,
  ) -> torch.Tensor:
    del sensor_cfg, robot_name
    min_pads = self._min_pads if min_pads is None else min_pads
    cos_threshold = self._cos_threshold if cos_threshold is None else cos_threshold
    require_spin = self._require_spin if require_spin is None else require_spin
    curriculum_term = (
      self._curriculum_term if curriculum_term is None else curriculum_term
    )
    default_target_speed = (
      self._default_target_speed
      if default_target_speed is None
      else default_target_speed
    )

    sensor: ContactSensor = env.scene[self._sensor_name]
    if sensor.data.found is None or sensor.data.normal is None:
      return torch.zeros(env.num_envs, device=env.device)

    robot = env.scene[self._robot_name]
    quats = robot.data.body_link_pose_w[:, self._tip_body_ids, 3:7]
    pad_w = quat_apply(
      quats, self._pad_axes_t.to(quats.dtype).expand_as(quats[..., :3])
    )

    normal = sensor.data.normal  # (N, n_tips, 3), primary -> secondary
    n_tips = min(normal.shape[1], pad_w.shape[1])
    align = (normal[:, :n_tips] * pad_w[:, :n_tips]).sum(dim=-1).abs()
    is_pad = (sensor.data.found[:, :n_tips] > 0) & (align > float(cos_threshold))
    held = (is_pad.float().sum(dim=-1) >= float(min_pads)).float()

    if not require_spin:
      return held
    # Scale by how much of the target rate is actually being delivered, so a
    # motionless grip scores 0 and only rotation-while-holding pays.
    return held * _spin_gate(env, curriculum_term, default_target_speed)

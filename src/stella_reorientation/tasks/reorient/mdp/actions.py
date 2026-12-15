# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg


class JointPositionOffsetEMAAction(JointPositionAction):
  """Joint position action: default_pos + action * scale, with EMA smoothing and warmup hold."""

  cfg: "JointPositionOffsetEMAActionCfg"

  def __init__(self, cfg: "JointPositionOffsetEMAActionCfg", env):
    super().__init__(cfg, env)

    self._action_scale = cfg.action_scale
    # Per-target EMA factor, normalized to a ``(1, N)`` tensor. A scalar is
    # broadcast over every target; a sequence supplies one factor per target in
    # ``_target_ids`` order (the real-hand per-joint lag calibration).
    self._ema_alpha = self._resolve_ema_alpha(
      cfg.ema_alpha, self._target_ids.numel(),
      self._entity.data.default_joint_pos.device,
    )
    self._warmup_time_s = cfg.warmup_time_s
    self._max_target_delta = self._resolve_max_target_delta(
      cfg.max_target_delta,
      self._target_ids.numel(),
      self._entity.data.default_joint_pos.device,
    )

    self._default_joint_pos = self._entity.data.default_joint_pos[
      :, self._target_ids
    ].clone()

    soft_limits = self._entity.data.soft_joint_pos_limits[:, self._target_ids]
    self._lower_limits = soft_limits[..., 0]
    self._upper_limits = soft_limits[..., 1]

    self._prev_target = self._default_joint_pos.clone()

  def _resolve_ema_alpha(
    self,
    ema_alpha: float | list[float] | tuple[float, ...],
    num_targets: int,
    device: torch.device,
  ) -> torch.Tensor:
    """Normalize ``ema_alpha`` into a ``(1, num_targets)`` tensor.

    A scalar becomes a constant vector across every target. A sequence must have
    exactly ``num_targets`` entries -- one per joint, in target order -- and gives
    each joint its own first-order lag (matching the real hand's per-joint
    response, which ranges ~0.08 s on the thumb to ~0.20 s on the distal joints).
    """
    if isinstance(ema_alpha, (float, int)):
      return torch.full((1, num_targets), float(ema_alpha), device=device)
    if len(ema_alpha) != num_targets:
      raise ValueError(
        f"ema_alpha has {len(ema_alpha)} entries, expected one per target "
        f"({num_targets})."
      )
    return torch.tensor(
      ema_alpha, dtype=torch.float32, device=device
    ).reshape(1, -1)

  def _resolve_max_target_delta(
    self,
    max_target_delta: float | list[float] | tuple[float, ...] | None,
    num_targets: int,
    device: torch.device,
  ):
    """Normalize ``max_target_delta`` into a per-target clamp bound.

    ``None`` disables the limiter. A scalar broadcasts over every target. A
    sequence supplies one ceiling per target in ``_target_ids`` order, so a subset
    of joints (e.g. the thumb base and middle-finger base) can be given a tighter
    per-step cap than the rest.
    """
    if max_target_delta is None:
      return None
    if isinstance(max_target_delta, (float, int)):
      return float(max_target_delta)
    if len(max_target_delta) != num_targets:
      raise ValueError(
        f"max_target_delta has {len(max_target_delta)} entries, expected one per "
        f"target ({num_targets})."
      )
    return torch.tensor(
      max_target_delta, dtype=torch.float32, device=device
    ).reshape(1, -1)

  def process_actions(self, actions: torch.Tensor):
    self._raw_actions[:] = actions
    clamped = torch.clamp(actions, -1.0, 1.0)

    raw_target = self._default_joint_pos + clamped * self._action_scale
    raw_target = torch.clamp(raw_target, self._lower_limits, self._upper_limits)

    smoothed = (
      self._ema_alpha * raw_target + (1.0 - self._ema_alpha) * self._prev_target
    )

    if self._max_target_delta is not None:
      # Hard cap on how far the target may travel in one control step. Applied
      # AFTER the EMA so it bounds what the PD controller is actually handed --
      # limiting the pre-EMA target would leave the smoothed one free to overshoot
      # the cap while catching up over the following steps.
      delta = smoothed - self._prev_target
      smoothed = self._prev_target + delta.clamp(
        -self._max_target_delta, self._max_target_delta
      )

    in_warmup = (
      self._env.episode_length_buf * self._env.step_dt < self._warmup_time_s
    ).unsqueeze(-1)
    self._processed_actions = torch.where(in_warmup, self._default_joint_pos, smoothed)
    self._prev_target = self._processed_actions.clone()

  @property
  def processed_action(self) -> torch.Tensor:
    return self._processed_actions

  def reset(self, env_ids: torch.Tensor) -> None:
    super().reset(env_ids)
    self._prev_target[env_ids] = self._default_joint_pos[env_ids]


@dataclass(kw_only=True)
class JointPositionOffsetEMAActionCfg(JointPositionActionCfg):
  """Configuration for offset + EMA action with warmup.

  The three knobs bound different things and are not interchangeable:

  - ``action_scale`` sets the reachable TRAVEL (rad at |action| = 1). Lowering it
    to slow the hand also shrinks how far a finger can move, which is what lets a
    finger leave the grasp and come back -- the release-reposition-reengage cycle
    a spin gait is built on (see ``scripts/check_grasp.py``).
  - ``ema_alpha`` sets the RATE at which the target approaches a commanded pose,
    leaving the travel untouched: the full range is still reachable, it just takes
    more steps. This is the knob for slowing the whole speed distribution. A
    scalar applies one rate to every joint; a 16-length sequence gives each joint
    (in actuator order) its own rate, for matching the real hand's per-joint lag.
  - ``max_target_delta`` is a hard per-step ceiling in rad. It only bites on the
    tail, so it is a safety limit rather than a way to slow typical motion.

  MEASURED on the released tip-spin policies (256 envs x 500 steps): with
  ``action_scale`` 0.70 and ``ema_alpha`` 0.5 the single-step ceiling is
  ``0.70 * 0.5 * 2 = 0.70`` rad and the observed max is 0.68, i.e. the policy runs
  close to bang-bang. Per-step target motion is p50 0.07-0.08, p99 0.52-0.54 rad.
  """

  action_scale: float = 0.5
  ema_alpha: float | list[float] | tuple[float, ...] = 0.5
  warmup_time_s: float = 0.4
  # rad per control step; ``None`` disables the limiter entirely, which is the
  # behaviour every existing checkpoint was trained under. A scalar applies one
  # ceiling to every target; a sequence gives each joint (in actuator order) its
  # own cap, so a subset of joints can be slowed harder than the rest.
  max_target_delta: float | list[float] | tuple[float, ...] | None = None

  def build(self, env) -> JointPositionOffsetEMAAction:
    return JointPositionOffsetEMAAction(self, env)

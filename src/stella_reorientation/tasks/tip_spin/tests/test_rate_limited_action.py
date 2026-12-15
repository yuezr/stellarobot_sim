# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The per-step rate limiter on the joint-position action term.

The limiter is what makes the ``_slow`` tasks deployable at a bounded hand speed,
and it is applied inside ``process_actions`` where nothing downstream can observe
that it was skipped. Both halves are pinned here: that it actually bounds motion,
and that leaving it off reproduces the old behaviour bit-for-bit (every shipped
checkpoint was trained without it).

Pure tensor maths against a stubbed entity/env -- no MuJoCo, no GPU.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.tasks.reorient.mdp.actions import (
  JointPositionOffsetEMAAction,
  JointPositionOffsetEMAActionCfg,
)

_NUM_ENVS = 4
_NUM_JOINTS = 6
_STEP_DT = 0.05


class _StubTerm(JointPositionOffsetEMAAction):
  """Construct the term without mjlab's entity/manager machinery.

  ``JointPositionAction.__init__`` resolves scene entities and joint patterns,
  none of which exists here; the arithmetic under test lives entirely in
  ``process_actions`` and depends only on the attributes set below.
  """

  def __init__(self, cfg, default_pos, step_dt=_STEP_DT):
    self.cfg = cfg
    self._action_scale = cfg.action_scale
    self._ema_alpha = cfg.ema_alpha
    self._warmup_time_s = cfg.warmup_time_s
    self._max_target_delta = cfg.max_target_delta

    self._default_joint_pos = default_pos.clone()
    # Wide enough that the soft-limit clamp never binds, so a failure here can
    # only come from the EMA or the limiter.
    self._lower_limits = torch.full_like(default_pos, -10.0)
    self._upper_limits = torch.full_like(default_pos, 10.0)
    self._prev_target = default_pos.clone()
    self._raw_actions = torch.zeros_like(default_pos)

    class _Env:
      pass

    self._env = _Env()
    self._env.step_dt = step_dt
    # Past warmup by default; tests that care set this explicitly.
    self._env.episode_length_buf = torch.full((default_pos.shape[0],), 100)


def _make(max_target_delta=None, ema_alpha=0.5, action_scale=0.7):
  default_pos = torch.zeros(_NUM_ENVS, _NUM_JOINTS)
  cfg = JointPositionOffsetEMAActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    warmup_time_s=0.4,
    max_target_delta=max_target_delta,
  )
  return _StubTerm(cfg, default_pos)


def test_default_is_off():
  """Every shipped checkpoint trained with no limiter; the default must keep it off."""
  assert JointPositionOffsetEMAActionCfg(
    entity_name="robot", actuator_names=(".*",)
  ).max_target_delta is None


def test_disabled_limiter_is_bit_identical():
  """``None`` must reproduce the pre-limiter arithmetic exactly.

  Compared against a literal transcription of the original EMA, not against the
  limiter set to a huge value: ``prev + (smoothed - prev).clamp(...)``
  reassociates the float ops and lands ~3e-8 away even when the clamp never
  binds. Harmless for a run trained with the limiter on, but it means ``None``
  has to skip the branch rather than clamp to something large -- otherwise every
  shipped +Y/+Z checkpoint is evaluated against subtly different physics.
  """
  term = _make(max_target_delta=None)
  prev = term._prev_target.clone()
  for _ in range(5):
    actions = torch.randn(_NUM_ENVS, _NUM_JOINTS)
    expected = term._ema_alpha * torch.clamp(
      term._default_joint_pos + actions.clamp(-1.0, 1.0) * term._action_scale,
      term._lower_limits,
      term._upper_limits,
    ) + (1.0 - term._ema_alpha) * prev
    term.process_actions(actions)
    torch.testing.assert_close(term.processed_action, expected, rtol=0, atol=0)
    prev = term.processed_action.clone()


def test_enabled_limiter_is_a_no_op_when_it_never_binds():
  """A limit above the EMA's own ceiling changes nothing beyond float rounding."""
  off = _make(max_target_delta=None)
  huge = _make(max_target_delta=1e3)
  for _ in range(5):
    actions = torch.randn(_NUM_ENVS, _NUM_JOINTS)
    off.process_actions(actions)
    huge.process_actions(actions)
    torch.testing.assert_close(
      off.processed_action, huge.processed_action, rtol=0, atol=1e-6
    )


def test_limiter_bounds_every_joint_every_step():
  """Full-amplitude actions, alternating sign -- the worst case for step size."""
  mtd = 0.05
  term = _make(max_target_delta=mtd)
  prev = term._prev_target.clone()
  for i in range(20):
    actions = torch.full((_NUM_ENVS, _NUM_JOINTS), 1.0 if i % 2 == 0 else -1.0)
    term.process_actions(actions)
    step = (term.processed_action - prev).abs()
    assert float(step.max()) <= mtd + 1e-6, f"step {i}: {float(step.max())}"
    prev = term.processed_action.clone()


def test_limiter_does_not_reduce_reachable_travel():
  """The point of limiting rate rather than ``action_scale``: full travel survives.

  A saturated action must still walk the target all the way to
  ``action_scale``; the limiter only makes it take more steps.
  """
  term = _make(max_target_delta=0.05, action_scale=0.7)
  actions = torch.ones(_NUM_ENVS, _NUM_JOINTS)
  for _ in range(200):
    term.process_actions(actions)
  torch.testing.assert_close(
    term.processed_action,
    torch.full((_NUM_ENVS, _NUM_JOINTS), 0.7),
    rtol=0,
    atol=1e-4,
  )


def test_ema_alpha_slows_approach_without_capping_travel():
  """The other slow-down knob, pinned for the same reason.

  A lower alpha must reach the same endpoint, just later -- if it changed the
  endpoint it would be an ``action_scale`` change in disguise.
  """
  fast = _make(ema_alpha=0.5)
  slow = _make(ema_alpha=0.32)
  actions = torch.ones(_NUM_ENVS, _NUM_JOINTS)

  fast.process_actions(actions)
  slow.process_actions(actions)
  assert float(slow.processed_action.max()) < float(fast.processed_action.max())

  for _ in range(200):
    fast.process_actions(actions)
    slow.process_actions(actions)
  torch.testing.assert_close(
    slow.processed_action, fast.processed_action, rtol=0, atol=1e-4
  )


def test_warmup_holds_default_pose_then_limits():
  """Warmup pins the target; the first post-warmup step must still be limited.

  That step differences against the held default pose, so an unlimited term would
  jump the full EMA amount there -- exactly the transient a hardware speed limit
  exists to prevent.
  """
  mtd = 0.05
  term = _make(max_target_delta=mtd)
  actions = torch.ones(_NUM_ENVS, _NUM_JOINTS)

  term._env.episode_length_buf = torch.zeros(_NUM_ENVS, dtype=torch.long)
  term.process_actions(actions)
  torch.testing.assert_close(
    term.processed_action, torch.zeros(_NUM_ENVS, _NUM_JOINTS), rtol=0, atol=0
  )

  term._env.episode_length_buf = torch.full((_NUM_ENVS,), 100)
  prev = term.processed_action.clone()
  term.process_actions(actions)
  assert float((term.processed_action - prev).abs().max()) <= mtd + 1e-6


@pytest.mark.parametrize("mtd", [0.02, 0.1, 0.34])
def test_implied_speed_is_the_advertised_one(mtd):
  """``max_target_delta / ctrl_dt`` is what the deploy sidecar publishes as a speed."""
  term = _make(max_target_delta=mtd)
  actions = torch.ones(_NUM_ENVS, _NUM_JOINTS)
  prev = term._prev_target.clone()
  term.process_actions(actions)
  speed = float((term.processed_action - prev).abs().max()) / _STEP_DT
  assert speed <= mtd / _STEP_DT + 1e-6

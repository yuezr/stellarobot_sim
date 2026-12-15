# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Behavior contracts for the shared cage counter ownership."""

from types import SimpleNamespace

import torch

from stella_reorientation.tasks.pose_reach import mdp
from stella_reorientation.tasks.pose_reach.mdp import terminations
from stella_reorientation.tasks.pose_reach.mdp.cage import (
  CAGE_DROP_MAX_OUTSIDE_STEPS,
  CageEscapePenalty,
  cage_drop,
  drop_indicator,
  update_cage_penalty_counter,
)


def test_cage_drop_uses_shared_counter_behavior():
  env = SimpleNamespace(
    _cage_penalty_counter=torch.tensor([9.0, 10.0]),
    num_envs=2,
    device="cpu",
  )

  result = cage_drop(env, max_outside_steps=10)

  assert torch.equal(result, torch.tensor([False, True]))


def test_cage_public_compatibility_reexports_remain_available():
  assert mdp.CageEscapePenalty is CageEscapePenalty
  assert mdp.cage_drop is cage_drop
  assert terminations.CageEscapePenalty is CageEscapePenalty
  assert terminations.cage_drop is cage_drop


# ---------------------------------------------------------------------------
# Eq. (10)'s d_t: the flat drop indicator
# ---------------------------------------------------------------------------


def _control_step(counter: torch.Tensor, outside: bool, threshold: int):
  """One control step's worth of the two terms, **in the manager's order**.

  ``termination_manager.compute()`` runs at ``manager_based_rl_env.py:429`` and
  ``reward_manager.compute()`` at ``:433``, and the counter is only advanced
  inside the reward term -- so both read the value the *previous* step published.
  Modelling that order here is the point: a test that updated the counter first
  would agree with the shipped code by accident on this and disagree on the
  episode boundary.
  """
  env = SimpleNamespace(
    _cage_penalty_counter=counter, num_envs=1, device=counter.device
  )
  terminated = cage_drop(env, max_outside_steps=threshold)
  env._cage_penalty_counter = update_cage_penalty_counter(
    counter, torch.tensor([outside], dtype=torch.bool)
  )
  return terminated, drop_indicator(counter, threshold), env


def test_drop_indicator_is_flat_above_the_threshold() -> None:
  """0 below the threshold, exactly 1 at and above it -- never an interpolation.

  The term this replaced was ``outside * counter / max_outside_steps``: at
  weight -300 that charged a *rate* for staying outside, so the longer the object
  was out the more each step cost. Eq. (10)'s ``d_t`` is an indicator, and the
  difference is not cosmetic -- a duration penalty competes with the episode's
  own length.
  """
  counter = torch.arange(0.0, 16.0)
  indicator = drop_indicator(counter, max_outside_steps=10)

  assert torch.equal(indicator[:10], torch.zeros(10))
  assert torch.equal(indicator[10:], torch.ones(6))
  # And it does not keep growing past the threshold the way the ramp did.
  assert torch.equal(indicator, indicator.clamp(0.0, 1.0))


def test_drop_indicator_fires_on_the_same_step_as_the_termination() -> None:
  """The drop costs 80 once, on the step the episode ends -- not twice.

  Reading the post-update counter inside the reward term is the obvious-looking
  mistake: the counter reaches the threshold at step *t* while ``cage_drop``
  still reads *t-1*, so both *t* and *t+1* would look like a drop, and the
  penalty would land one step before the termination rather than on it.
  """
  threshold = CAGE_DROP_MAX_OUTSIDE_STEPS
  counter = torch.zeros(1)
  fired = []

  for step in range(threshold + 3):
    terminated, d_t, env = _control_step(counter, outside=True, threshold=threshold)
    if bool(terminated[0]) or float(d_t[0]) > 0.0:
      fired.append((step, bool(terminated[0]), float(d_t[0])))
    if bool(terminated[0]):
      # The episode is over; the manager resets before the next step.
      break
    counter = env._cage_penalty_counter

  # The counter is published by the reward term and incremented once per step,
  # so the first step whose *published* value is the threshold is index
  # ``threshold`` -- the 11th step the object has been outside.
  assert fired == [(threshold, True, 1.0)], (
    f"expected one step where the termination and d_t coincide, got {fired}"
  )


def test_reading_the_post_update_counter_would_move_the_penalty_early() -> None:
  """Pins *why* the pre-update read is load-bearing, by exhibiting the drift.

  With the post-update counter the indicator turns on one step before
  ``cage_drop`` does -- the penalty would precede the event it prices.
  """
  threshold = CAGE_DROP_MAX_OUTSIDE_STEPS
  counter = torch.full((1,), float(threshold - 1))

  terminated, d_t, env = _control_step(counter, outside=True, threshold=threshold)

  assert not bool(terminated[0]), "the termination reads the same stale counter"
  assert float(d_t[0]) == 0.0
  # The counter is now at the threshold, so the post-update read would have
  # returned 1 on this step instead.
  assert float(env._cage_penalty_counter[0]) >= threshold
  assert float(drop_indicator(env._cage_penalty_counter, threshold)[0]) == 1.0


def test_a_recovered_object_never_pays() -> None:
  """Outside for fewer than the threshold steps, then back inside: no penalty."""
  threshold = CAGE_DROP_MAX_OUTSIDE_STEPS
  counter = torch.zeros(1)

  for _ in range(threshold - 1):
    terminated, d_t, env = _control_step(counter, outside=True, threshold=threshold)
    assert not bool(terminated[0]) and float(d_t[0]) == 0.0
    counter = env._cage_penalty_counter

  for _ in range(threshold):
    terminated, d_t, env = _control_step(counter, outside=False, threshold=threshold)
    assert not bool(terminated[0]) and float(d_t[0]) == 0.0
    counter = env._cage_penalty_counter

  # Decaying, not instant: the counter is a hysteresis buffer, so a brief escape
  # that comes back inside is forgiven rather than accumulated.
  assert float(counter[0]) < float(threshold)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contracts for POISE Eq. (10)'s two effort terms and for the term group.

The pair replaced two things that were *not* the paper's: ``torque`` was the
normalised ``sum((tau / tau_max)^2)`` at weight -24, and there was no power term
at all (``energy_penalty`` was ``sum(|qdot| |tau|)``, which is neither the
paper's quantity nor registered). Both changes alter what is measured, so a test
that only checked "the term is finite" would pass on either form. These pin the
*form*: raw vs normalised, and signed-then-squared vs squared-then-summed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from stella_reorientation.tasks.pose_reach.config import pose_reach_config
from stella_reorientation.tasks.pose_reach.mdp.rewards import (
  PAPER_POWER_WEIGHT,
  PAPER_TORQUE_WEIGHT,
  power_penalty,
  torque_penalty,
)
from stella_reorientation.tasks.pose_reach.pose_reach_terms import (
  build_pose_reach_rewards,
)


def _env(torque: torch.Tensor, joint_vel: torch.Tensor, **extra) -> SimpleNamespace:
  """Fake env exposing only what the two terms read.

  ``qfrc_actuator`` and ``joint_vel`` are the same tensor *shape* by
  construction in mjlab -- both are sliced by ``indexing.joint_v_adr`` -- which
  is why the fake gives them the same width and no separate actuator axis.
  """
  data = SimpleNamespace(
    qfrc_actuator=torque,
    joint_vel=joint_vel,
    **extra,
  )
  return SimpleNamespace(
    scene={"robot": SimpleNamespace(data=data)},
    num_envs=torque.shape[0],
    device=torque.device,
  )


def _cfg(joint_ids=slice(None)):
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  return SceneEntityCfg("robot", joint_ids=joint_ids)


# ---------------------------------------------------------------------------
# Eq. (10)'s -0.10 ||tau||^2
# ---------------------------------------------------------------------------


def test_torque_penalty_is_the_raw_sum_of_squares() -> None:
  """``sum(tau^2)`` in (N m)^2, taken straight off the joint-space torque."""
  torque = torch.tensor([[1.0, 2.0, 3.0]])
  term = torque_penalty(_env(torque, torch.zeros_like(torque)))

  assert torch.allclose(term, torch.tensor([14.0]))


def test_torque_penalty_does_not_normalise_by_an_effort_limit() -> None:
  """An actuator effort limit in the data must not change the value.

  This is the whole of the rewrite. The normalised form divided each joint by
  its own ``tau_max`` -- 0.1468 to 0.6494 N m on GaiaPro -- so an equal torque on
  a weak and a strong actuator cost 4.4x more on the weak one. The raw form
  charges them the same, which is what ``||tau||^2`` means. A future edit that
  "restores efficiency weighting" re-divides by these and fails here.
  """
  torque = torch.tensor([[0.1, 0.2, 0.3]])
  limits = torch.tensor([[0.1468, 0.3, 0.6494]])

  without = torque_penalty(_env(torque, torch.zeros_like(torque)))
  with_limits = torque_penalty(
    _env(torque, torch.zeros_like(torque), actuator_effort_limit=limits)
  )

  assert torch.equal(without, with_limits)
  assert torch.allclose(with_limits, torch.tensor([0.14]))


def test_torque_penalty_is_quadratic_in_the_torque() -> None:
  """Scaling tau by k scales the term by k^2 -- a property the raw form has."""
  torque = torch.tensor([[0.1, -0.25]])
  base = torque_penalty(_env(torque, torch.zeros_like(torque)))
  scaled = torque_penalty(_env(3.0 * torque, torch.zeros_like(torque)))

  assert torch.allclose(scaled, 9.0 * base)


def test_torque_penalty_honours_the_joint_selection() -> None:
  torque = torch.tensor([[1.0, 2.0, 3.0]])
  term = torque_penalty(
    _env(torque, torch.zeros_like(torque)), asset_cfg=_cfg([2])
  )

  assert torch.allclose(term, torch.tensor([9.0]))


# ---------------------------------------------------------------------------
# Eq. (10)'s -0.15 (tau^T qdot)^2
# ---------------------------------------------------------------------------


def test_power_penalty_squares_the_signed_inner_product() -> None:
  """``(sum tau_i qdot_i)^2``, not ``sum (tau_i qdot_i)^2``.

  The two differ exactly when joints do opposite-sign work, and that is the case
  the term exists for: a hand holding a posture against a load has joints
  pushing and others yielding, so the *net* work rate is what is near zero.
  Summing the squares first would charge that posture as if every joint were
  driving, which is the torque penalty over again.
  """
  torque = torch.tensor([[1.0, 1.0]])
  joint_vel = torch.tensor([[1.0, -1.0]])

  term = power_penalty(_env(torque, joint_vel))

  assert torch.allclose(term, torch.tensor([0.0]))
  # The rejected form would have returned 2.0 here.
  assert not torch.allclose(term, torch.tensor([2.0]))


def test_power_penalty_uses_the_paired_joint_velocity() -> None:
  """Index alignment: with one joint selected, only that tau/qdot pair counts."""
  torque = torch.tensor([[0.5, 4.0]])
  joint_vel = torch.tensor([[0.25, 0.0]])

  term = power_penalty(_env(torque, joint_vel), asset_cfg=_cfg([0]))

  assert torch.allclose(term, torch.tensor([0.015625]))


def test_power_penalty_is_non_negative_and_zero_when_still() -> None:
  torque = torch.tensor([[-1.0, 2.0], [0.0, 0.0]])
  joint_vel = torch.tensor([[-3.0, 2.0], [5.0, -5.0]])

  term = power_penalty(_env(torque, joint_vel))

  assert torch.all(term >= 0.0)
  assert torch.allclose(term[0], torch.tensor([7.0**2]))
  assert torch.allclose(term[1], torch.tensor([0.0]))


def test_power_penalty_refuses_misaligned_shapes() -> None:
  """A silent broadcast or truncation would pair torque with the wrong joint."""
  torque = torch.zeros((1, 3))
  joint_vel = torch.zeros((1, 4))

  with pytest.raises(ValueError, match="element-aligned"):
    power_penalty(_env(torque, joint_vel))


# ---------------------------------------------------------------------------
# The registered group
# ---------------------------------------------------------------------------


def _rewards():
  return build_pose_reach_rewards(cage_escape_bodies=(".*_palm_link",))


def test_the_registered_terms_are_exactly_the_audited_set() -> None:
  """An exact-set assertion, so a new term cannot be registered quietly.

  The set is Eq. (10) minus its 0.05 ``r^grasp`` (Eq. 8-9, still to land) plus
  one deliberate exception, ``palm_contact`` -- a non-paper penalty added because
  Eq. (8)'s ``Q_t``, the paper's own instrument for this, measures near-inert on
  this hand (0.014-0.038 across the 1250-iteration run of 2026-09-22, against a
  0.05 registration weight). Its full argument is at the term's docstring in
  ``mdp/rewards.py`` and in ``build_pose_reach_rewards``.

  The point of listing it here rather than dropping the assertion: the exception
  is now visible to anyone who changes the reward set, and the next non-paper term
  has to be argued for in this test as well.

  ``action_rate`` is the second one, and a *restoration* rather than an exception:
  retired 2026-09-21 with the other reorient inheritances, back 2026-10-15 because
  ``Policy/mean_std`` climbs without bound in its absence. Added to this set on
  purpose rather than by editing the assertion quietly -- the whole point of an
  exact-set test is that the diff shows up here.
  """
  assert set(_rewards()) == {
    "cage_escape",  # - 80 * d_t
    "pose_reach",  # + r^pose
    "goal_completion",  # + r^goal
    "torque",  # - 0.10 ||tau||^2
    "power",  # - 0.15 (tau^T qdot)^2
    "palm_contact",  # NOT in Eq. (10); see the docstring
    "action_rate",  # NOT in Eq. (10); restored 2026-10-15, see the docstring
  }


def test_the_retired_non_paper_terms_are_not_registered() -> None:
  """Deleted, not zero-weighted: a zero weight still costs a compute pass and
  still reads as "the paper has a hand-pose penalty" to the next reader.

  ``action_rate`` is no longer in the list -- it is registered again -- but
  ``action_rate_combined`` still is, and that pair is the assertion worth keeping:
  the restored term had to be **written** for this task, not imported from
  ``tasks/reorient``. A silent import would drag that module's curriculum
  decoration and its ``jerk_scale`` default into this reward set, and the two
  files' notions of "the action" are the same only by coincidence of both reading
  ``action_manager``'s history buffers.
  """
  rewards = _rewards()

  assert "action_rate" in rewards
  for name in ("hand_pose", "tip_slide", "finger_collision"):
    assert name not in rewards
  for name in (
    "hand_pose_penalty",
    "action_rate_combined",
    "tip_slide_penalty",
    "finger_self_collision_penalty",
    "energy_penalty",
  ):
    assert not hasattr(_mdp(), name), f"{name} is still exported by mdp"


def test_the_exploration_tax_reads_the_unclamped_policy_output() -> None:
  """The term's whole value is that it is not saturated, so pin what it reads.

  A penalty on the *clamped* or *EMA-smoothed* action would be flat once the
  policy's noise pushed ``|a|`` to 1, which is exactly the regime it has to act in
  (sigma reached 103.9 against an ``init_std`` of 0.5). So it must read
  ``action_manager``'s raw history buffers -- the sampler's own draw, stored before
  any term applies scale, offset, EMA or clamp.
  """
  term = _mdp().action_rate_penalty

  action = torch.tensor([[0.9, -0.9]])
  term_env = _action_env(action=action, prev=torch.zeros(1, 2), prev_prev=torch.zeros(1, 2))
  value = term(term_env)
  # 2 * 0.9^2 (first order) + 2 * (0.9 - 0)^2 (second order, 1:1)
  assert value.item() == pytest.approx(2 * 0.9**2 + 2 * 0.9**2)

  # An eight-fold larger draw keeps charging eight-fold per unit, so nothing here
  # saturates the way a clamped action would.
  big = term(_action_env(action=action * 8, prev=torch.zeros(1, 2), prev_prev=torch.zeros(1, 2)))
  assert big.item() == pytest.approx(64 * value.item())


def test_the_exploration_tax_uses_the_second_difference_not_a_second_copy() -> None:
  """``a - 2a_prev + a_prev_prev``, which is the point: three quarters of the tax
  is the jerk half, and it is *not* the same as charging the first difference
  twice."""
  term = _mdp().action_rate_penalty

  # A constant action: first difference 0, second difference 0.
  flat = torch.full((1, 3), 0.4)
  assert term(_action_env(action=flat, prev=flat, prev_prev=flat)).item() == pytest.approx(0.0)

  # A ramp: first difference constant 0.1, second difference 0.
  a, b, c = torch.full((1, 3), 0.3), torch.full((1, 3), 0.2), torch.full((1, 3), 0.1)
  assert term(_action_env(action=a, prev=b, prev_prev=c)).item() == pytest.approx(
    3 * 0.1**2
  )

  # A zig-zag: first difference 0.2, second difference 0.4.
  up, down = torch.full((1, 3), 0.2), torch.full((1, 3), 0.0)
  assert term(_action_env(action=up, prev=down, prev_prev=up)).item() == pytest.approx(
    3 * 0.2**2 + 3 * 0.4**2
  )


def test_the_exploration_tax_refuses_misaligned_action_history() -> None:
  with pytest.raises(ValueError, match="element-aligned"):
    _mdp().action_rate_penalty(
      _action_env(
        action=torch.zeros(1, 3), prev=torch.zeros(1, 3), prev_prev=torch.zeros(1, 2)
      )
    )


def test_the_exploration_tax_is_registered_at_a_weight_that_cannot_dominate() -> None:
  """``-0.2``, and the ceiling is the claim: at ``init_std`` the term has to cost
  about a saturated ``pose_reach``, not several times the whole reward.

  The expected tax is ``n_joints * (2 + 6) * sigma^2``, dimensionless in action
  units; ``pose_reach``'s ceiling is ``30 * (1/6 + 1/4)`` per step. The historical
  ``-1.0`` fails this by design -- it is why restoring the *name* is not the same
  as restoring the *value*.
  """
  n_joints = 21
  init_std = 0.5
  weight = abs(_rewards()["action_rate"].weight)

  tax_at_init = weight * n_joints * 8.0 * init_std**2
  pose_ceiling = pose_reach_config.POSE_REACH_WEIGHT * (1.0 / 6.0 + 1.0 / 4.0)

  assert _rewards()["action_rate"].weight == pose_reach_config.ACTION_RATE_WEIGHT
  assert tax_at_init < 3.0 * pose_ceiling, (
    f"at init_std the exploration tax is {tax_at_init:.1f}/step against a "
    f"{pose_ceiling:.1f} pose ceiling; that is the -1.0 failure mode again"
  )
  assert abs(_rewards()["action_rate"].weight) != 1.0


def _action_env(
  *, action: torch.Tensor, prev: torch.Tensor, prev_prev: torch.Tensor
) -> SimpleNamespace:
  """Fake env exposing only the action history ``action_rate_penalty`` reads.

  Deliberately *not* the action *term*: the term reads ``action_manager``'s raw
  buffers, so the fake has no ``env.action_manager.get_term(...)`` at all -- an
  implementation that reached for the term's processed output could not be tested
  through this.
  """
  return SimpleNamespace(
    action_manager=SimpleNamespace(
      action=action, prev_action=prev, prev_prev_action=prev_prev
    )
  )


def test_the_effort_weights_are_the_papers_literals() -> None:
  """Literals, reproduced from Eq. (10), not read back from the constants.

  Writing them out is the point: the constants exist so the numbers have one
  documented home, and this asserts that home still holds the paper's values.
  ``mdp/rewards.py`` records that they are measurably near-inert on this hand and
  why that is the correct reading rather than a bug to scale away.
  """
  rewards = _rewards()

  assert rewards["torque"].weight == -0.10
  assert rewards["power"].weight == -0.15
  assert PAPER_TORQUE_WEIGHT == 0.10
  assert PAPER_POWER_WEIGHT == 0.15


def test_the_drop_indicator_is_registered_at_the_papers_weight() -> None:
  """``- 80 * d_t``, down from the ramp's -300. See ``cage.drop_indicator``."""
  assert _rewards()["cage_escape"].weight == -80.0


def _mdp():
  from stella_reorientation.tasks.pose_reach import mdp

  return mdp

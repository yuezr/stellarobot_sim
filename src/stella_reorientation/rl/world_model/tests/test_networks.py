# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Shape and initial-condition contracts for the four networks.

The initial conditions get tests of their own because they are load-bearing
rather than cosmetic: a world model whose output layer is not zero starts its
recursive rollout by injecting noise into its own next input, and an actor that
starts at full amplitude fills the replay with a regime the task never visits.
Both failures are invisible in a loss curve for the first few thousand steps.

Every width is asserted against a layout built here, so a hard-coded dimension
anywhere in ``networks.py`` fails these rather than merely being suspicious.
"""

from __future__ import annotations

import torch

from stella_reorientation.rl.world_model.networks import (
  Actor,
  Critic,
  FailureHead,
  WorldModel,
  default_error_floor,
)
from stella_reorientation.rl.world_model.observations import DynamicsLayout
from stella_reorientation.rl.world_model.state import StateLayout
from stella_reorientation.rl.world_model.tests.synthetic import random_state

_JOINTS = 3
_LAYOUT = StateLayout(num_joints=_JOINTS)
_DYNAMICS = DynamicsLayout(state=_LAYOUT, context_dim=5)
_CONTACT = 8
_CONTROL = 4


def _model(hidden=(16, 16), amp=False) -> WorldModel:
  return WorldModel(
    _DYNAMICS, _CONTROL, _CONTACT, hidden=hidden, amp=amp
  )


def test_the_error_floor_matches_the_delta_blocks():
  floor = default_error_floor(_LAYOUT)
  assert floor.shape == (_LAYOUT.delta_dim,)
  assert _LAYOUT.delta_dim == 2 * _JOINTS + 12
  # Six blocks: q, qd, object position, orientation, linear and angular velocity.
  q, qd, position, rotation, linear, angular = floor.split(
    (_JOINTS, _JOINTS, 3, 3, 3, 3)
  )
  for block, expected in (
    (q, 0.003),
    (qd, 0.05),
    (position, 0.001),
    (rotation, 0.005),
    (linear, 0.02),
    (angular, 0.05),
  ):
    assert torch.all(block == expected), f"got {block.unique().tolist()}"


def test_the_world_model_is_a_no_op_at_initialisation():
  """Zero output layer and zero running mean: predicting "nothing changes"."""
  model = _model()
  x = random_state(_LAYOUT, 4)
  dynamics = _DYNAMICS.pack(x, torch.zeros(4, 5), torch.zeros(4, 9))
  x1, contact = model(x, torch.zeros(4, _CONTROL), dynamics)
  assert torch.equal(x1, x)
  # The contact bias is -3, i.e. a probability of ~0.05 -- near the base rate of
  # "this fingertip is touching something" rather than a coin flip.
  assert torch.allclose(contact, torch.full_like(contact, -3.0))
  assert 0.04 < float(torch.sigmoid(contact).mean()) < 0.06


def test_step_packs_the_three_blocks_the_way_the_model_reads_them():
  model = _model()
  x = random_state(_LAYOUT, 2)
  u = torch.randn(2, _CONTROL)
  context = torch.randn(2, 5)
  disturbance = torch.randn(2, 9)
  packed = torch.cat((x, context, disturbance), -1)
  a = model(x, u, packed)
  b = model.step(x, u, context, disturbance)
  assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_the_input_width_follows_the_layout_not_a_constant():
  wider = DynamicsLayout(state=StateLayout(num_joints=_JOINTS + 2), context_dim=5)
  model = WorldModel(wider, _CONTROL, _CONTACT, hidden=(8,), amp=False)
  assert model.norm.mean.numel() == wider.dim + _CONTROL
  assert model.net[0].in_features == wider.dim + _CONTROL
  assert model.net[-1].out_features == wider.state.delta_dim + _CONTACT


def test_the_delta_normaliser_uses_a_tighter_floor_than_the_input():
  """A near-constant delta is a fact about the dynamics, not float noise."""
  model = _model()
  assert model.delta_norm.eps < model.norm.eps


def test_the_zero_init_still_learns():
  """Zero weights would be a dead network if the *gradient* were zero too."""
  model = _model()
  x = random_state(_LAYOUT, 4)
  dynamics = _DYNAMICS.pack(x, torch.zeros(4, 5), torch.zeros(4, 9))
  x1, contact = model(x, torch.zeros(4, _CONTROL), dynamics)
  loss = (x1 - random_state(_LAYOUT, 4)).square().mean() + contact.square().mean()
  loss.backward()
  assert model.net[-1].weight.grad is not None
  assert torch.isfinite(model.net[-1].weight.grad).all()
  assert float(model.net[-1].weight.grad.abs().sum()) > 0


def test_the_actor_starts_near_zero_and_stays_bounded():
  actor = Actor(obs_dim=12, control_dim=_CONTROL, hidden=(16,))
  action = actor(torch.randn(64, 12))
  assert action.shape == (64, _CONTROL)
  assert float(action.abs().max()) <= 1.0
  # The final layer is orthogonal with gain 0.01, so the untrained command is
  # two orders of magnitude inside the [-1, 1] box, not merely on its edge.
  assert float(action.abs().max()) < 0.1


def test_the_critic_returns_one_value_per_sample():
  critic = Critic(dim=12, hidden=(16,), amp=False)
  value = critic(torch.randn(5, 12))
  assert value.shape == (5,)
  assert torch.isfinite(value).all()


def test_the_failure_head_takes_state_and_context_side_by_side():
  head = FailureHead(state_dim=_LAYOUT.dim, context_dim=7, hidden=(16,))
  features = head.features(torch.randn(3, _LAYOUT.dim), torch.randn(3, 7))
  assert features.shape == (3, _LAYOUT.dim + 7)
  logit = head(features)
  assert logit.shape == (3,)
  assert torch.isfinite(logit).all()


def test_the_contact_head_width_is_what_the_caller_asked_for():
  model = WorldModel(_DYNAMICS, _CONTROL, 5, hidden=(8,), amp=False)
  x = random_state(_LAYOUT, 2)
  _, contact = model(
    x, torch.zeros(2, _CONTROL), _DYNAMICS.pack(x, torch.zeros(2, 5), torch.zeros(2, 9))
  )
  assert contact.shape == (2, 5)

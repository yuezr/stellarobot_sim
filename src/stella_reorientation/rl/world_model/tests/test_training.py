# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the supervised world-model loop.

Three things here cannot be caught by a loss curve, so each gets a property:

``open_loop reads only the start``
    The whole point of an open-loop rollout is that no later recorded state is
    read. A teacher-forced implementation trains a model that is never deployed,
    and it *reduces* the loss, so nothing downstream notices.

``the measured push is applied``
    The environment's velocity impulse lands after the reward instant and is not
    predictable from the model's input. Replaying it is what keeps the rollout
    aligned; dropping it makes every disturbed transition an unexplained jump.

``masking is not rescaling``
    Zeroing a step must not change the gradient magnitude of the steps that
    remain. Dividing by the batch size instead of the mask sum would make the
    learning rate a function of how often the policy dropped the object.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.rl.world_model.networks import WorldModel
from stella_reorientation.rl.world_model.observations import DynamicsLayout
from stella_reorientation.rl.world_model.state import StateLayout, integrate
from stella_reorientation.rl.world_model.tests.synthetic import (
  random_state,
  sampled_batch,
)
from stella_reorientation.rl.world_model.training import (
  DEFAULT_WINDOW,
  LossWeights,
  _state_cost,
  fit_world_model,
  open_loop,
  update_statistics,
  world_model_loss,
)

_JOINTS = 3
_LAYOUT = StateLayout(num_joints=_JOINTS)
_DYNAMICS = DynamicsLayout(state=_LAYOUT, context_dim=5)
_CONTROL = 4
_CONTACT = 8


def _model(hidden=(16, 16)) -> WorldModel:
  return WorldModel(_DYNAMICS, _CONTROL, _CONTACT, hidden=hidden, amp=False)


def _batch(batch=4, window=4, seed=0):
  generator = torch.Generator().manual_seed(seed)
  return sampled_batch(
    _LAYOUT,
    batch=batch,
    window=window,
    control_dim=_CONTROL,
    contact_dim=_CONTACT,
    generator=generator,
  )


def test_the_default_window_is_the_planned_one():
  assert DEFAULT_WINDOW == 8


def test_the_rollout_never_reads_a_later_recorded_state():
  """Scrambling every ``x`` after the first must not move a single prediction."""
  data, context = _batch()
  model = _model()
  reference = open_loop(model, data, context, 4)
  scrambled = {key: value.clone() for key, value in data.items()}
  scrambled["x"][:, 1:] = random_state(_LAYOUT, 12).reshape(4, 3, _LAYOUT.dim)
  after = open_loop(model, scrambled, context, 4)
  for (a, _), (b, _) in zip(reference, after, strict=True):
    assert torch.equal(a, b)


def test_the_measured_push_carries_the_state_across_the_boundary():
  """With the zero-initialised model, step 2 starts at ``integrate(x0, push0)``."""
  data, context = _batch()
  model = _model()
  predicted = open_loop(model, data, context, 4)
  assert torch.equal(predicted[0][0], data["x"][:, 0])
  expected = integrate(_LAYOUT, data["x"][:, 0], data["push"][:, 0])
  assert torch.equal(predicted[1][0], expected)


def test_the_last_step_does_not_need_a_push():
  data, context = _batch()
  data["push"][:, -1] = float("nan")
  model = _model()
  # ``world_model_loss`` runs the whole window and never integrates past its end.
  loss, _ = world_model_loss(model, data, context)
  assert torch.isfinite(loss)


def test_a_longer_rollout_than_the_batch_raises():
  data, context = _batch(window=2)
  with pytest.raises(ValueError, match="the batch holds 2"):
    open_loop(_model(), data, context, 3)


def test_masking_a_step_removes_it_without_rescaling_the_others():
  data, context = _batch()
  model = _model()
  short, _ = world_model_loss(model, data, context, window=2)
  data["mask"][:, 2:] = 0.0
  masked, _ = world_model_loss(model, data, context, window=4)
  assert torch.allclose(short, masked, atol=1e-6)


def test_the_loss_parts_add_up_to_the_loss():
  data, context = _batch()
  model = _model()
  weights = LossWeights(state=2.0, contact=3.0, force=0.5)
  loss, metrics = world_model_loss(model, data, context, weights=weights)
  total = (
    weights.state * metrics["wm/state"]
    + weights.contact * metrics["wm/contact"]
    + weights.force * metrics["wm/force"]
  )
  assert torch.allclose(loss.detach(), total, atol=1e-6)


def test_the_metrics_are_detached():
  data, context = _batch()
  loss, metrics = world_model_loss(_model(), data, context)
  assert loss.requires_grad
  assert all(not value.requires_grad for value in metrics.values())


def test_found_channels_outside_the_head_raise():
  data, context = _batch()
  with pytest.raises(ValueError, match="outside the 8-channel"):
    world_model_loss(_model(), data, context, found_channels=9)


def test_statistics_are_folded_in_the_order_the_model_reads():
  data, context = _batch(batch=4, window=4)
  model = _model()
  update_statistics(model, data, context)
  assert float(model.norm.count) == 16.0
  assert float(model.delta_norm.count) == 16.0
  expected = torch.cat(
    (
      data["x"],
      context[data["env"]].unsqueeze(1).expand(-1, 4, -1),
      data["aux"],
      data["u"],
    ),
    -1,
  ).reshape(-1, _DYNAMICS.dim + _CONTROL)
  assert torch.allclose(model.norm.mean, expected.mean(0), atol=1e-5)


def test_an_explicit_mask_keeps_the_holdout_out_of_the_statistics():
  data, context = _batch(batch=4, window=4)
  model = _model()
  keep = torch.ones_like(data["mask"])
  keep[2:] = 0.0
  update_statistics(model, data, context, mask=keep)
  assert float(model.norm.count) == 8.0


def test_the_gradient_reaches_the_model_after_a_statistics_update():
  data, context = _batch()
  model = _model()
  update_statistics(model, data, context)
  loss, _ = world_model_loss(model, data, context)
  loss.backward()
  assert model.net[-1].weight.grad is not None
  assert torch.isfinite(model.net[-1].weight.grad).all()
  assert float(model.net[-1].weight.grad.abs().sum()) > 0
  # The input normaliser is data, not parameters: no gradient, no update.
  assert not model.norm.mean.requires_grad


class _RecordingBuffer:
  """A buffer stand-in that reports which splits were drawn."""

  def __init__(self, batch):
    self.batch = batch
    self.holdout = []

  def sample(self, batch_size, window, holdout=False, **kwargs):
    self.holdout.append(holdout)
    return self.batch


def test_fitting_never_touches_the_holdout():
  """The gate is "an environment it has not seen"; a draw from it is a leak."""
  data, context = _batch(batch=8, window=4)
  buffer = _RecordingBuffer(data)
  model = _model()
  report = fit_world_model(model, buffer, context, steps=3, statistics_batches=1)
  assert buffer.holdout  # ``sample`` was actually called
  assert not any(buffer.holdout)
  assert report.steps == 3
  assert set(report.history[0]) >= {"wm/loss", "wm/state", "wm/contact"}
  # The normaliser saw the same train-only draw.
  assert float(model.norm.count) > 0


def test_fitting_refuses_to_average_a_non_finite_loss():
  """``nan`` in the history would look like a finished run in every summary."""
  data, context = _batch()
  data["x1"] = data["x1"].clone()
  data["x1"][0, 0, 0] = float("nan")
  with pytest.raises(FloatingPointError, match="non-finite at step"):
    fit_world_model(_model(), _RecordingBuffer(data), context, steps=2)


def test_it_can_learn_a_transition_it_is_shown():
  """A linear map from ``(x, u)`` to the delta, which the model has never seen.

  The point is not the accuracy -- that is the gate's job on real data -- but
  that the whole path (pack, predict, integrate, mask, normalise) carries
  gradient well enough to descend, which a shape-correct but wired-wrong
  implementation would not.
  """
  generator = torch.Generator().manual_seed(0)
  batch, window = 32, 4
  map_ = torch.randn(_DYNAMICS.dim + _CONTROL, _LAYOUT.delta_dim, generator=generator)
  context = torch.zeros(batch, 5)
  u = torch.randn(batch, window, _CONTROL, generator=generator)
  x = [random_state(_LAYOUT, batch, generator)]
  targets = []
  for j in range(window):
    features = torch.cat((x[-1], context, torch.zeros(batch, 9), u[:, j]), -1)
    x1 = integrate(_LAYOUT, x[-1], 0.01 * features @ map_)
    targets.append(x1)
    x.append(x1)
  data = {
    "x": torch.stack(x[:window], 1),
    "x1": torch.stack(targets, 1),
    "push": torch.zeros(batch, window, _LAYOUT.delta_dim),
    "u": u,
    "aux": torch.zeros(batch, window, 9),
    "contact": torch.zeros(batch, window, _CONTACT),
    "mask": torch.ones(batch, window),
    "env": torch.zeros(batch, dtype=torch.long),
  }

  model = _model(hidden=(64, 64))
  update_statistics(model, data, context)
  optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
  with torch.no_grad():
    initial, _ = world_model_loss(model, data, context)
  for _ in range(300):
    optimiser.zero_grad()
    loss, _ = world_model_loss(model, data, context)
    loss.backward()
    optimiser.step()
  final, _ = world_model_loss(model, data, context)
  assert float(final) < 0.2 * float(initial), (
    f"loss went {float(initial):.4f} -> {float(final):.4f}"
  )


def _stratum_batch(labels: torch.Tensor):
  """A batch whose per-step stratum labels are supplied rather than sampled."""
  data, context = _batch(batch=labels.shape[0], window=labels.shape[1], seed=3)
  data["stratum"] = labels.clone()
  return data, context


def test_the_statistics_pass_fills_one_spread_per_stratum():
  # 64 transitions per stratum: below that the model falls back to the global
  # spread on purpose, so a smaller fixture would test the fallback, not this.
  labels = torch.zeros(32, 4, dtype=torch.long)
  labels[16:] = 3
  data, context = _stratum_batch(labels)
  generator = torch.Generator().manual_seed(11)
  # Both spreads sit above ``default_error_floor`` (its largest entry is
  # 0.05), because a floored dimension is scaled by the floor and two floors
  # do not differ -- the ratio measured below is capped by exactly that.
  quiet = 1e-2 * torch.randn(64, _LAYOUT.delta_dim, generator=generator)
  loud = 1e-1 * torch.randn(64, _LAYOUT.delta_dim, generator=generator)
  # Overwrite the targets so the two strata really do have different spreads:
  # the label is only a label, the statistics come from the transitions.
  data["x1"][:16] = integrate(_LAYOUT, data["x"][:16], quiet.reshape(16, 4, -1))
  data["x1"][16:] = integrate(_LAYOUT, data["x"][16:], loud.reshape(16, 4, -1))
  model = _model()
  update_statistics(model, data, context)
  assert float(model.strata_norm[0].count) == 64.0
  assert float(model.strata_norm[3].count) == 64.0
  assert float(model.strata_norm[1].count) == 0.0
  assert float(model.strata_norm[0].std().mean()) < float(
    model.strata_norm[3].std().mean()
  )


def test_the_same_error_costs_more_in_a_quiet_stratum():
  """The point of the per-stratum spread: the gate scores medians, not RMS.

  One batch, one model, two labellings -- so the physical error is identical and
  the only thing that changes is the spread it is divided by. A global scale is
  set by the loud tail, so a quiet step's error is measured against a ruler cut
  for a violent one.
  """
  labels = torch.zeros(32, 4, dtype=torch.long)
  labels[16:] = 3
  statistics, context = _stratum_batch(labels)
  generator = torch.Generator().manual_seed(11)
  # Both spreads sit above ``default_error_floor`` (its largest entry is
  # 0.05), because a floored dimension is scaled by the floor and two floors
  # do not differ -- the ratio measured below is capped by exactly that.
  quiet = 1e-2 * torch.randn(64, _LAYOUT.delta_dim, generator=generator)
  loud = 1e-1 * torch.randn(64, _LAYOUT.delta_dim, generator=generator)
  statistics["x1"][:16] = integrate(
    _LAYOUT, statistics["x"][:16], quiet.reshape(16, 4, -1)
  )
  statistics["x1"][16:] = integrate(
    _LAYOUT, statistics["x"][16:], loud.reshape(16, 4, -1)
  )
  model = _model()
  update_statistics(model, statistics, context)

  scored, _ = _stratum_batch(torch.zeros(32, 4, dtype=torch.long))
  quiet_cost = float(world_model_loss(model, scored, context)[1]["wm/state"])
  scored["stratum"] = torch.full((32, 4), 3, dtype=torch.long)
  loud_cost = float(world_model_loss(model, scored, context)[1]["wm/state"])
  # 10x in spread is 10x in cost on Huber's linear branch -- not the 100x a
  # square would give -- less the dimensions whose spread is under the floor,
  # which both strata share. Measured 5.6x.
  assert quiet_cost > 4 * loud_cost, f"{quiet_cost:.4f} vs {loud_cost:.4f}"


def test_a_stratum_with_too_few_transitions_keeps_the_global_spread():
  """A std fitted on a handful of rows must not weight thousands of them."""
  data, context = _batch()
  model = _model()
  update_statistics(model, data, context)  # no labels: no per-stratum rows
  assert float(model.strata_norm[1].count) == 0.0
  scale = model.delta_scale(torch.ones(3, dtype=torch.long))
  expected = torch.maximum(model.delta_norm.std(), model.error_floor)
  assert torch.allclose(scale, expected.expand(3, -1))


def test_a_stratum_label_the_model_does_not_have_raises():
  data, context = _batch()
  model = _model()
  update_statistics(model, data, context)
  with pytest.raises(IndexError, match="stratum labels"):
    model.delta_scale(torch.full((2,), 4, dtype=torch.long))


def test_a_batch_without_labels_is_scored_on_the_global_spread():
  """Diagnostics and hand-built batches predate the strata; they must still run."""
  data, context = _batch()
  model = _model()
  update_statistics(model, data, context)
  plain, _ = world_model_loss(model, data, context)
  labelled = dict(data)
  labelled["stratum"] = torch.zeros(4, 4, dtype=torch.long)
  on_global = world_model_loss(model, labelled, context)[0]
  # Stratum 0 has no statistics here, so it falls back to the global spread and
  # the loss is the same number.
  assert torch.allclose(plain, on_global)


def test_the_state_cost_is_absolute_error():
  """L1, because the gate scores medians: ``|e|`` is minimised by the median."""
  cost = _state_cost(torch.tensor([[0.0, 0.5, 1.0, 2.0]]))
  assert torch.allclose(cost, torch.tensor([0.875]))


def test_a_positive_knee_moves_the_loud_end_to_quadratic():
  """``delta=1`` is the Huber form, kept reachable for a comparison run.

  ``0.5 * 0.5**2 = 0.125`` inside the knee, ``1 * (2 - 0.5) = 1.5`` outside; a
  square would have charged 4.0 for the second.
  """
  error = torch.tensor([[0.0, 0.5, 1.0, 2.0]])
  huber = _state_cost(error, delta=1.0)
  assert torch.allclose(huber, torch.tensor([0.53125]))
  assert float(huber) < float(_state_cost(error))


def _fit_constant(target: torch.Tensor, cost, steps: int = 400, lr: float = 0.05):
  """The scalar ``c`` that minimises ``mean(cost(c - target))``."""
  value = torch.zeros((), requires_grad=True)
  optimiser = torch.optim.Adam([value], lr=lr)
  for _ in range(steps):
    optimiser.zero_grad()
    loss = cost(value - target.reshape(-1, 1)).mean()
    loss.backward()
    optimiser.step()
  return float(value.detach())


def test_a_heavy_tailed_target_is_fitted_towards_the_median():
  """The property that motivates L1, on a toy: 5 % of the rows sit 30 spreads
  out, and the L1 fit ignores them while a square chases them.

  This is the object block in miniature -- the model was emitting deltas 1.5x
  the true median because a squared cost is minimised by the mean, and the mean
  of a heavy-tailed target is not where the gate reads.
  """
  generator = torch.Generator().manual_seed(0)
  target = 0.1 * torch.randn(2000, generator=generator)
  target[:100] = 3.0
  median_fit = _fit_constant(target, _state_cost)
  mean_fit = _fit_constant(target, lambda e: e.square().mean(-1))
  assert abs(median_fit) < abs(mean_fit), f"{median_fit:.3f} vs {mean_fit:.3f}"
  assert abs(median_fit - float(target.median())) < 0.05


def test_a_loud_transition_cannot_outvote_the_quiet_ones():
  """The other reason for L1: a square spends itself on the 1 % that moves
  furthest (measured: 36 % of the loss on the loudest 0.1 % of elements)."""
  quiet = _state_cost(torch.full((_LAYOUT.delta_dim,), 0.7))
  loud = _state_cost(torch.full((_LAYOUT.delta_dim,), 20.0))
  # A square would make a 20-sigma error 816x the cost of a 0.7-sigma one.
  assert float(loud) < 30 * float(quiet), f"{float(loud):.3f} vs {float(quiet):.3f}"
  # Linear, so twice the error is exactly twice the cost; a square is four.
  twice = _state_cost(torch.full((_LAYOUT.delta_dim,), 40.0))
  assert torch.allclose(twice, 2 * loud)

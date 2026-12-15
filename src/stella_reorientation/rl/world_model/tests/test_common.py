# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for :class:`~...common.RunningNorm` and ``mlp``.

The normaliser has no physics in it, so every test here is about a failure mode
that shows up as a *silently wrong number* rather than an exception: statistics
that depend on batch size, a dead column that divides by zero, a count that
never freezes, a checkpoint that resumes with the wrong horizon of data. Each
property is checked against arithmetic done in the test, not against another
call to the same class.
"""

from __future__ import annotations

import torch
from torch import nn

from stella_reorientation.rl.world_model.common import RunningNorm, mlp


def test_mlp_has_the_requested_input_and_output_widths():
  net = mlp(4, [8, 6], 2)
  assert isinstance(net, nn.Sequential)
  assert net(torch.zeros(3, 4)).shape == (3, 2)
  # Two hidden layers, each a Linear + activation; one output Linear.
  assert len(net) == 2 * 2 + 1


def test_layer_norm_is_inserted_after_each_hidden_layer():
  """The world model needs it: its input mixes radians, metres and gain ratios."""
  net = mlp(4, [8], 2, layer_norm=True)
  assert sum(isinstance(layer, nn.LayerNorm) for layer in net) == 1
  assert sum(isinstance(layer, nn.LayerNorm) for layer in mlp(4, [8], 2)) == 0


def test_statistics_converge_to_the_data():
  norm = RunningNorm(3)
  data = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]])
  norm.update(data)
  assert torch.allclose(norm.mean, data.mean(0), atol=1e-6)
  # ``unbiased=False``: these are the population variances, which is what a
  # normaliser wants -- the sample correction would make std depend on n.
  assert torch.allclose(norm.var, data.var(0, unbiased=False), atol=1e-6)


def test_the_result_does_not_depend_on_how_the_data_was_split():
  """A parallel-variance combine, so two batches equal one concatenated batch."""
  data = torch.randn(64, 3, generator=_gen())
  split = RunningNorm(3)
  split.update(data[:10])
  split.update(data[10:])
  once = RunningNorm(3)
  once.update(data)
  assert torch.allclose(split.mean, once.mean, atol=1e-6)
  assert torch.allclose(split.var, once.var, atol=1e-6)


def test_a_dead_column_does_not_divide_by_zero():
  """The perturbation cache is zero except on the steps an impulse fired."""
  norm = RunningNorm(2)
  norm.update(torch.zeros(64, 2))
  assert torch.isfinite(norm.std()).all()
  assert torch.allclose(norm.std()[0], torch.tensor(norm.eps), atol=1e-7)
  assert torch.isfinite(norm(torch.zeros(4, 2))).all()


def test_non_finite_rows_are_dropped_rather_than_poisoning_the_mean():
  norm = RunningNorm(2)
  norm.update(
    torch.tensor([[1.0, 1.0], [float("nan"), 2.0], [3.0, 3.0], [float("inf"), 4.0]])
  )
  assert float(norm.count) == 2.0
  assert torch.allclose(norm.mean, torch.tensor([2.0, 2.0]), atol=1e-6)


def test_the_count_freezes_at_max_count():
  norm = RunningNorm(2, max_count=4)
  norm.update(torch.randn(10, 2, generator=_gen()))
  assert float(norm.count) == 4.0
  frozen = norm.mean.clone()
  norm.update(torch.full((10, 2), 1000.0))
  assert torch.equal(norm.mean, frozen)


def test_the_freezing_survives_a_checkpoint():
  """A resumed run must not start moving statistics the training run had frozen."""
  norm = RunningNorm(2, max_count=4)
  norm.update(torch.randn(4, 2, generator=_gen()))
  restored = RunningNorm(2, max_count=4)
  restored.load_state_dict(norm.state_dict())
  assert restored._host_count == 4.0
  frozen = restored.mean.clone()
  restored.update(torch.full((4, 2), 1000.0))
  assert torch.equal(restored.mean, frozen)


def test_updating_does_not_build_a_graph():
  norm = RunningNorm(2)
  x = torch.randn(8, 2, requires_grad=True)
  norm.update(x)
  assert norm.mean.grad_fn is None
  assert not norm.mean.requires_grad


def test_the_forward_normalises_by_the_running_standard_deviation():
  norm = RunningNorm(1)
  norm.update(torch.tensor([[0.0], [2.0]]))
  out = norm(torch.tensor([[0.0], [2.0]]))
  # mean 1, population std 1 (plus eps in quadrature, hence the tolerance).
  assert torch.allclose(out, torch.tensor([[-1.0], [1.0]]), atol=1e-2)


def _gen(seed: int = 0) -> torch.Generator:
  return torch.Generator().manual_seed(seed)

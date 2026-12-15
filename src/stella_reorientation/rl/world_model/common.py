# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The two building blocks every network in this package shares.

Nothing here knows about the task, the state layout or the environment: an MLP
and a running normaliser. They live together because they are the only pieces
of ``networks.py`` that are *not* shaped by the MDP, and because the normaliser
has enough sharp edges that it deserves a module of its own.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["RunningNorm", "mlp"]


def mlp(
  inp: int,
  hidden: list[int] | tuple[int, ...],
  out: int,
  act=nn.ELU,
  layer_norm: bool = False,
) -> nn.Sequential:
  """``inp -> hidden... -> out``, with ``act`` after every hidden layer.

  ``layer_norm`` is off by default and on for the world model: its input is a
  concatenation of quantities with wildly different scales (radians, metres,
  domain-randomisation ratios around 1.0), and even after ``RunningNorm`` a
  handful of columns -- the friction and gain ratios -- sit far from zero in a
  way the normaliser's ``eps`` deliberately does not flatten.
  """
  layers: list[nn.Module] = []
  width = inp
  for size in hidden:
    layers.append(nn.Linear(width, size))
    if layer_norm:
      layers.append(nn.LayerNorm(size))
    layers.append(act())
    width = size
  layers.append(nn.Linear(width, out))
  return nn.Sequential(*layers)


class RunningNorm(nn.Module):
  """Running mean/std from data, never from gradients; frozen at ``max_count``.

  The statistics are part of the model's *checkpoint*, not of the optimiser, so
  a resumed run normalises with the same numbers it trained with. They are
  updated inside ``torch.no_grad`` and by a parallel-variance combine, so the
  result does not depend on the batch size or on how many updates preceded it.

  Three behaviours are deliberate and each has a cost if removed:

  ``max_count``
    After enough samples the statistics stop moving. Otherwise the normaliser
    chases the controller's non-stationary data distribution -- as imagination
    starts producing more contact-rich states the input scale drifts with it --
    and the policy optimises a moving objective. ``2e8`` is high enough that a
    normal run never reaches it.

  ``eps``
    The denominator floors at 1e-2 in std units. A buffer can be all-zero in a
    column (the perturbation cache is zero except on the steps an impulse
    fired), and dividing by a variance of exactly zero is how a dead column
    becomes a NaN in every gradient.

  ``_host_count``
    ``count`` is a GPU buffer; reading it to compare against ``max_count``
    would synchronise once per update. The mirror is the only place the count
    is read as a Python float, and it is restored on ``load_state_dict`` so a
    resumed checkpoint freezes at the same point.
  """

  def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.zeros((), dtype=torch.float64))
    self.max_count = float(max_count)
    self.eps = float(eps)
    self._host_count = 0.0

  def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
    super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
    self._host_count = float(self.count)

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    """Fold ``x`` (``(..., dim)``) into the running statistics."""
    x = x.reshape(-1, x.shape[-1]).float()
    if x.shape[0] == 0 or self._host_count >= self.max_count:
      return
    x = x[torch.isfinite(x).all(-1)]
    x = x[: max(0, int(self.max_count - self._host_count))]
    if not x.shape[0]:
      return
    n = x.shape[0]
    self._host_count += n
    batch_mean = x.mean(0)
    batch_var = x.var(0, unbiased=False)
    total = self.count + n
    delta = batch_mean - self.mean
    self.mean += delta * n / total
    self.var = (
      self.var * self.count
      + batch_var * n
      + delta**2 * self.count * n / total
    ) / total
    self.count = total

  def std(self) -> torch.Tensor:
    return torch.sqrt(self.var + self.eps**2)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / self.std()
